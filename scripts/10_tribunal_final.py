"""Fase V (Cierre): Tribunal final en conjunto de prueba no visto (AN74202)."""

from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

# Asegurar importación de módulos locales desde scripts/
RUTA_SCRIPTS = Path(__file__).resolve().parent
if str(RUTA_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(RUTA_SCRIPTS))

from estilo_unitec import aplicar_estilo, AZUL
from preprocesador import SEMILLA, VARIABLE_OBJETIVO

# Aplicar estilo gráfico institucional UNITEC (18 pt negrita, sin cuadrícula, 300 DPI)
aplicar_estilo()

# =========================================================================
# 1. Carga de datos, partición estratificada y modelos candidatos
# =========================================================================
RAIZ_PROYECTO = RUTA_SCRIPTS.parent
RUTA_MATRIZ = RAIZ_PROYECTO / "datos" / "matriz_modelado.parquet"
RUTA_JOBLIB = RAIZ_PROYECTO / "modelos" / "torneo_candidatos.joblib"
RUTA_REPORTES = RAIZ_PROYECTO / "reportes"
RUTA_FIGURAS = RUTA_REPORTES / "figuras" / "avance2"

RUTA_REPORTES.mkdir(parents=True, exist_ok=True)
RUTA_FIGURAS.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(RUTA_MATRIZ)
X = df.drop(columns=[VARIABLE_OBJETIVO])
y = df[VARIABLE_OBJETIVO]

# Misma partición estratificada 80/20 de las Directivas 10 y 11
_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=SEMILLA,
)

candidatos = joblib.load(RUTA_JOBLIB)
UMBRAL = 0.50
n_test = int(len(y_test))
tasa_base_test = float(y_test.mean())

print("=" * 90)
print("FASE V - TRIBUNAL FINAL EN CONJUNTO DE PRUEBA (UMBRAL = 0.50)")
print("=" * 90)
print(f"Prueba: {n_test:,} registros | Fugas reales = {int(y_test.sum()):,} ({tasa_base_test * 100:.4f}%)")

# =========================================================================
# 2. Evaluación de los 4 modelos y de la línea base trivial
# =========================================================================
filas_metricas = []
curvas_roc = {}
curvas_pr = {}
matrices_confusion = {}

for nombre, estimador in candidatos.items():
    if hasattr(estimador, "predict_proba"):
        puntajes = estimador.predict_proba(X_test)[:, 1]
        y_pred = (puntajes >= UMBRAL).astype(int)
        brier = float(brier_score_loss(y_test, puntajes))
    else:
        # SVC(probability=False) usa decision_function para el ordenamiento y umbral 0.0 (equiv. 0.50)
        puntajes = estimador.decision_function(X_test)
        y_pred = estimador.predict(X_test).astype(int)
        brier = np.nan

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_test, puntajes))
    pr_auc = float(average_precision_score(y_test, puntajes))

    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_test, y_pred).ravel()]
    matrices_confusion[nombre] = (tn, fp, fn, tp)

    fpr, tpr, _ = roc_curve(y_test, puntajes)
    curvas_roc[nombre] = (fpr, tpr, roc_auc)

    prec_curva, rec_curva, _ = precision_recall_curve(y_test, puntajes)
    curvas_pr[nombre] = (rec_curva, prec_curva, pr_auc)

    filas_metricas.append(
        {
            "modelo": nombre,
            "accuracy": round(acc, 6),
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
            "roc_auc": round(roc_auc, 6),
            "pr_auc": round(pr_auc, 6),
            "brier": round(brier, 6) if not np.isnan(brier) else np.nan,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        }
    )

# Línea base trivial: predecir que ningún cliente se fuga (y_pred = 0, prob = 0.0)
y_pred_trivial = np.zeros(n_test, dtype=int)
y_prob_trivial = np.zeros(n_test, dtype=float)
tn_t, fp_t, fn_t, tp_t = [int(v) for v in confusion_matrix(y_test, y_pred_trivial).ravel()]

filas_metricas.append(
    {
        "modelo": "Línea base trivial (nadie se fuga)",
        "accuracy": round(float(accuracy_score(y_test, y_pred_trivial)), 6),
        "precision": round(float(precision_score(y_test, y_pred_trivial, zero_division=0)), 6),
        "recall": round(float(recall_score(y_test, y_pred_trivial, zero_division=0)), 6),
        "f1": round(float(f1_score(y_test, y_pred_trivial, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob_trivial)), 6),
        "pr_auc": round(float(average_precision_score(y_test, y_prob_trivial)), 6),
        "brier": round(float(brier_score_loss(y_test, y_prob_trivial)), 6),
        "tn": tn_t,
        "fp": fp_t,
        "fn": fn_t,
        "tp": tp_t,
    }
)

df_metricas = pd.DataFrame(filas_metricas)
# Ordenar por ROC-AUC descendente dejando la línea base trivial al final
df_modelos = df_metricas[df_metricas["modelo"] != "Línea base trivial (nadie se fuga)"].sort_values(
    by="roc_auc", ascending=False
)
df_trivial = df_metricas[df_metricas["modelo"] == "Línea base trivial (nadie se fuga)"]
df_metricas_ordenado = pd.concat([df_modelos, df_trivial], ignore_index=True)

ruta_metricas_csv = RUTA_REPORTES / "10_tribunal_metricas.csv"
df_metricas_ordenado.to_csv(ruta_metricas_csv, index=False, encoding="utf-8-sig")

# Seleccionar al ganador según el torneo en validación cruzada (Directiva 11)
# para evitar selección sesgada en el conjunto de prueba
ruta_torneo_cv = RUTA_REPORTES / "08_torneo_cv.csv"
if ruta_torneo_cv.exists():
    ganador_nombre = str(pd.read_csv(ruta_torneo_cv, encoding="utf-8-sig").iloc[0]["modelo"])
else:
    ganador_nombre = "HistGradientBoosting"
ganador_est = candidatos[ganador_nombre]

print("\nResultados en prueba (ordenados por ROC-AUC):")
for _, fila in df_metricas_ordenado.iterrows():
    brier_txt = f"{fila['brier']:.4f}" if pd.notna(fila["brier"]) else "N/A"
    print(
        f"  {fila['modelo']:36s} | Acc={fila['accuracy']:.4f} | Prec={fila['precision']:.4f} | "
        f"Rec={fila['recall']:.4f} | F1={fila['f1']:.4f} | AUC={fila['roc_auc']:.4f} | "
        f"PR-AUC={fila['pr_auc']:.4f} | Brier={brier_txt} | "
        f"CM=[TN={fila['tn']}, FP={fila['fp']}, FN={fila['fn']}, TP={fila['tp']}]"
    )
print(f"\nModelo ganador del torneo (seleccionado por CV en 08_torneo_cv.csv): {ganador_nombre}")

# =========================================================================
# 3. Figura 10_matriz_confusion_ganador.png
# =========================================================================
tn_g, fp_g, fn_g, tp_g = matrices_confusion[ganador_nombre]
matriz_g = np.array([[tn_g, fp_g], [fn_g, tp_g]])

fig_cm, ax_cm = plt.subplots(figsize=(12, 9.5))
cmap_unitec = LinearSegmentedColormap.from_list("unitec_blues", ["#F4F7FA", AZUL])
im = ax_cm.imshow(matriz_g, cmap=cmap_unitec, aspect="auto")

etiquetas_celdas = [
    [
        f"TN (Retenido correcto)\n{tn_g:,} ({tn_g / n_test:.1%})\nCliente retenido sin alarma",
        f"FP (Falsa alarma)\n{fp_g:,} ({fp_g / n_test:.1%})\nIncentivo innecesario",
    ],
    [
        f"FN (Fuga no detectada)\n{fn_g:,} ({fn_g / n_test:.1%})\nCliente perdido sin acción",
        f"TP (Fuga detectada)\n{tp_g:,} ({tp_g / n_test:.1%})\nFuga anticipada a tiempo",
    ],
]

umbral_color = matriz_g.max() * 0.55
for i in range(2):
    for j in range(2):
        color_txt = "white" if matriz_g[i, j] >= umbral_color else AZUL
        ax_cm.text(
            j,
            i,
            etiquetas_celdas[i][j],
            ha="center",
            va="center",
            color=color_txt,
            fontsize=18,
            fontweight="bold",
        )

ax_cm.set_xticks([0, 1])
ax_cm.set_yticks([0, 1])
ax_cm.set_xticklabels(["Predicho: Retenido (0)", "Predicho: Fuga (1)"])
ax_cm.set_yticklabels(["Real: Retenido (0)", "Real: Fuga (1)"])
ax_cm.set_xlabel("Predicción del modelo (umbral = 0.50)")
ax_cm.set_ylabel("Estado real del cliente")
ax_cm.set_title(f"Matriz de confusión en prueba: {ganador_nombre}", pad=20)

# Restaurar marco limpio alrededor de la matriz
for spine in ax_cm.spines.values():
    spine.set_visible(True)
    spine.set_color(AZUL)
    spine.set_linewidth(1.5)

plt.tight_layout()
ruta_fig_cm = RUTA_FIGURAS / "10_matriz_confusion_ganador.png"
fig_cm.savefig(ruta_fig_cm)
plt.close(fig_cm)

# =========================================================================
# 4. Figuras 10_roc.png y 10_pr.png (4 curvas + línea de referencia)
# =========================================================================
estilos_curvas = {
    "HistGradientBoosting": {"color": AZUL, "linestyle": "-", "linewidth": 3.2},
    "Random Forest": {"color": "#2E6F95", "linestyle": "--", "linewidth": 2.6},
    "SVM (RBF)": {"color": "#6C757D", "linestyle": "-.", "linewidth": 2.4},
    "Regresión Logística": {"color": "#A3B1C6", "linestyle": ":", "linewidth": 2.8},
}

# Curvas ROC
fig_roc, ax_roc = plt.subplots(figsize=(12, 9))
for nombre in df_modelos["modelo"]:
    fpr, tpr, auc_val = curvas_roc[nombre]
    est_plot = estilos_curvas.get(nombre, {"color": AZUL, "linestyle": "-", "linewidth": 2.5})
    ax_roc.plot(
        fpr,
        tpr,
        label=f"{nombre} (AUC = {auc_val:.4f})",
        **est_plot,
    )

ax_roc.plot([0, 1], [0, 1], color="#4A4A4A", linestyle="--", linewidth=2.0, label="Azar (AUC = 0.5000)")
ax_roc.set_xlabel("Tasa de falsos positivos (1 − Especificidad)")
ax_roc.set_ylabel("Tasa de verdaderos positivos (Recall)")
ax_roc.set_title("Curvas ROC comparativas en conjunto de prueba", pad=18)
ax_roc.set_xlim(0.0, 1.0)
ax_roc.set_ylim(0.0, 1.02)
ax_roc.legend(frameon=True, facecolor="white", edgecolor=AZUL, loc="lower right")

plt.tight_layout()
ruta_fig_roc = RUTA_FIGURAS / "10_roc.png"
fig_roc.savefig(ruta_fig_roc)
plt.close(fig_roc)

# Curvas Precision-Recall
fig_pr, ax_pr = plt.subplots(figsize=(12, 9))
for nombre in df_modelos["modelo"]:
    rec_c, prec_c, pr_val = curvas_pr[nombre]
    est_plot = estilos_curvas.get(nombre, {"color": AZUL, "linestyle": "-", "linewidth": 2.5})
    ax_pr.plot(
        rec_c,
        prec_c,
        label=f"{nombre} (PR-AUC = {pr_val:.4f})",
        **est_plot,
    )

ax_pr.axhline(
    tasa_base_test,
    color="#4A4A4A",
    linestyle="--",
    linewidth=2.2,
    label=f"Tasa base de fuga ({tasa_base_test:.4f})",
)
ax_pr.set_xlabel("Recall (Cobertura de fuga)")
ax_pr.set_ylabel("Precisión")
ax_pr.set_title("Curvas Precisión-Recall en conjunto de prueba", pad=18)
ax_pr.set_xlim(0.0, 1.0)
ax_pr.set_ylim(0.0, 1.02)
ax_pr.legend(frameon=True, facecolor="white", edgecolor=AZUL, loc="upper right")

plt.tight_layout()
ruta_fig_pr = RUTA_FIGURAS / "10_pr.png"
fig_pr.savefig(ruta_fig_pr)
plt.close(fig_pr)

# =========================================================================
# 5. Importancia por permutación del ganador (roc_auc, n_repeats=5)
# =========================================================================
print("\nCalculando importancia por permutación en prueba (scoring='roc_auc', n_repeats=5)...")
res_imp = permutation_importance(
    estimator=ganador_est,
    X=X_test,
    y=y_test,
    scoring="roc_auc",
    n_repeats=5,
    random_state=SEMILLA,
    n_jobs=-1,
)

df_imp = pd.DataFrame(
    {
        "variable": X_test.columns.tolist(),
        "importancia_media": res_imp.importances_mean,
        "importancia_std": res_imp.importances_std,
    }
).sort_values(by="importancia_media", ascending=False).reset_index(drop=True)

ruta_imp_csv = RUTA_REPORTES / "10_importancia.csv"
df_imp.to_csv(ruta_imp_csv, index=False, encoding="utf-8-sig")

print("\nImportancia por permutación (caída en ROC-AUC al permutar):")
for _, fila in df_imp.iterrows():
    print(f"  - {fila['variable']:24s}: {fila['importancia_media']:.5f} ± {fila['importancia_std']:.5f}")

# Figura de barras horizontales ordenadas ascendentemente para mostrar la más importante arriba
df_imp_plot = df_imp.sort_values(by="importancia_media", ascending=True).reset_index(drop=True)
fig_imp, ax_imp = plt.subplots(figsize=(14, 8.5))
barras_imp = ax_imp.barh(
    df_imp_plot["variable"],
    df_imp_plot["importancia_media"],
    xerr=df_imp_plot["importancia_std"],
    color=AZUL,
    edgecolor=AZUL,
    capsize=5,
    error_kw={"ecolor": "#4A4A4A", "elinewidth": 2.0},
)

max_imp = float((df_imp_plot["importancia_media"] + df_imp_plot["importancia_std"]).max())
for barra, media_v, std_v in zip(
    barras_imp,
    df_imp_plot["importancia_media"],
    df_imp_plot["importancia_std"],
):
    pos_x = max(media_v + std_v, 0.0) + max_imp * 0.02
    ax_imp.text(
        pos_x,
        barra.get_y() + barra.get_height() / 2.0,
        f"{media_v:.4f}",
        va="center",
        ha="left",
        color=AZUL,
        fontsize=18,
        fontweight="bold",
    )

ax_imp.set_xlim(min(0.0, float(df_imp_plot["importancia_media"].min()) * 1.1), max_imp * 1.24)
ax_imp.set_xlabel("Disminución media en ROC-AUC (n_repeats = 5)")
ax_imp.set_ylabel("Variable predictora")
ax_imp.set_title(f"Importancia por permutación en prueba: {ganador_nombre}", pad=18)

plt.tight_layout()
ruta_fig_imp = RUTA_FIGURAS / "10_importancia_permutacion.png"
fig_imp.savefig(ruta_fig_imp)
plt.close(fig_imp)

print("\nExportaciones generadas:")
print(f"  - Tabla tribunal final:       {ruta_metricas_csv}")
print(f"  - Tabla importancia perm.:    {ruta_imp_csv}")
print(f"  - Matriz de confusión:        {ruta_fig_cm}")
print(f"  - Curvas ROC:                 {ruta_fig_roc}")
print(f"  - Curvas Precision-Recall:    {ruta_fig_pr}")
print(f"  - Importancia permutación:    {ruta_fig_imp}")
print("=" * 90)
