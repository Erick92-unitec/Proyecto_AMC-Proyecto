"""Diagnóstico Avance 2: rejilla de regularización C para SVM (RBF) sin modificar campeón ni umbral."""

from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

# Configurar salida UTF-8 en consola Windows
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# Asegurar importación de módulos locales desde scripts/
RUTA_SCRIPTS = Path(__file__).resolve().parent
if str(RUTA_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(RUTA_SCRIPTS))

from estilo_unitec import AZUL, aplicar_estilo, resaltar
from preprocesador import SEMILLA, VARIABLE_OBJETIVO, construir_preprocesador

aplicar_estilo()

# =========================================================================
# 1. Rutas, partición estratificada y esquema de validación cruzada
# =========================================================================
RAIZ_PROYECTO = RUTA_SCRIPTS.parent
RUTA_MATRIZ = RAIZ_PROYECTO / "datos" / "matriz_modelado.parquet"
RUTA_REPORTES = RAIZ_PROYECTO / "reportes"
RUTA_FIGURAS = RUTA_REPORTES / "figuras" / "avance2"

RUTA_REPORTES.mkdir(parents=True, exist_ok=True)
RUTA_FIGURAS.mkdir(parents=True, exist_ok=True)

RUTA_CSV = RUTA_REPORTES / "26_rejilla_svm.csv"
RUTA_FIG = RUTA_FIGURAS / "26_rejilla_svm.png"

VALORES_C = [0.1, 1, 10]
LIMITE_SEGUNDOS_POR_C = 20 * 60

df = pd.read_parquet(RUTA_MATRIZ)
X = df.drop(columns=[VARIABLE_OBJETIVO])
y = df[VARIABLE_OBJETIVO]

# Misma partición estratificada 80/20 del torneo (prueba permanece intacta)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=SEMILLA,
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
SCORING = {
    "auc": "roc_auc",
    "recall": "recall",
    "ap": "average_precision",
}

print("=" * 88, flush=True)
print("DIAGNÓSTICO AVANCE 2 - REJILLA SVM (RBF) EN VALIDACIÓN CRUZADA (5-FOLD)", flush=True)
print("=" * 88, flush=True)
print(
    f"Entrenamiento: {len(X_train):,} filas | tasa base = {y_train.mean() * 100:.4f}% "
    f"| Prueba reservada: {len(X_test):,} filas",
    flush=True,
)
print(f"Valores de C a evaluar: {VALORES_C} | kernel='rbf', gamma='scale', class_weight='balanced'", flush=True)
print("Nota: este script es solo diagnóstico; no modifica el modelo campeón ni el umbral.", flush=True)

# =========================================================================
# 2. Evaluación por valor de C mediante cross_validate (n_jobs=-1)
# =========================================================================
resultados = []

for c_val in VALORES_C:
    print(f"\n--- Evaluando C={c_val} ---", flush=True)
    t_inicio = time.perf_counter()

    pipe_svm = Pipeline(
        steps=[
            ("preprocesador", construir_preprocesador(random_state=SEMILLA)),
            (
                "modelo",
                SVC(
                    kernel="rbf",
                    C=c_val,
                    gamma="scale",
                    class_weight="balanced",
                    random_state=SEMILLA,
                ),
            ),
        ]
    )

    cv_res = cross_validate(
        estimator=pipe_svm,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring=SCORING,
        return_train_score=True,
        n_jobs=-1,
    )

    duracion_s = time.perf_counter() - t_inicio

    auc_train = float(np.mean(cv_res["train_auc"]))
    auc_train_sd = float(np.std(cv_res["train_auc"], ddof=0))
    auc_val = float(np.mean(cv_res["test_auc"]))
    auc_val_sd = float(np.std(cv_res["test_auc"], ddof=0))
    brecha = auc_train - auc_val
    recall_val = float(np.mean(cv_res["test_recall"]))
    recall_val_sd = float(np.std(cv_res["test_recall"], ddof=0))
    pr_auc_val = float(np.mean(cv_res["test_ap"]))
    pr_auc_val_sd = float(np.std(cv_res["test_ap"], ddof=0))

    print(
        f"  C={c_val:<4} | Tiempo={duracion_s:.2f}s ({duracion_s / 60:.2f} min) | "
        f"AUC train={auc_train:.4f} | AUC val={auc_val:.4f} ± {auc_val_sd:.4f} | "
        f"Brecha={brecha:+.4f} | Recall={recall_val:.4f} ± {recall_val_sd:.4f} | "
        f"PR-AUC={pr_auc_val:.4f} ± {pr_auc_val_sd:.4f}",
        flush=True,
    )

    resultados.append(
        {
            "C": c_val,
            "auc_entrenamiento": round(auc_train, 6),
            "auc_entrenamiento_std": round(auc_train_sd, 6),
            "auc_validacion": round(auc_val, 6),
            "auc_validacion_std": round(auc_val_sd, 6),
            "brecha_auc": round(brecha, 6),
            "recall_validacion": round(recall_val, 6),
            "recall_validacion_std": round(recall_val_sd, 6),
            "pr_auc_validacion": round(pr_auc_val, 6),
            "pr_auc_validacion_std": round(pr_auc_val_sd, 6),
            "tiempo_s": round(duracion_s, 2),
        }
    )

    if duracion_s > LIMITE_SEGUNDOS_POR_C:
        raise RuntimeError(
            f"La configuración C={c_val} excedió el límite de 20 minutos ({duracion_s:.1f}s)."
        )

# =========================================================================
# 3. Exportación de resultados a CSV
# =========================================================================
df_res = pd.DataFrame(resultados)
df_res["ranking_auc"] = df_res["auc_validacion"].rank(ascending=False, method="min").astype(int)
df_res = df_res[
    [
        "ranking_auc",
        "C",
        "auc_entrenamiento",
        "auc_entrenamiento_std",
        "auc_validacion",
        "auc_validacion_std",
        "brecha_auc",
        "recall_validacion",
        "recall_validacion_std",
        "pr_auc_validacion",
        "pr_auc_validacion_std",
        "tiempo_s",
    ]
]
df_res.to_csv(RUTA_CSV, index=False, encoding="utf-8-sig")

# =========================================================================
# 4. Figura 26_rejilla_svm.png (AUC de validación por C con barras de error)
# =========================================================================
fig, ax = plt.subplots(figsize=(11, 7.5))

etiquetas_c = [str(c) for c in df_res["C"]]
aucs = df_res["auc_validacion"].to_numpy()
stds = df_res["auc_validacion_std"].to_numpy()
idx_mejor = int(np.argmax(aucs))

x_pos = np.arange(len(etiquetas_c))
barras = ax.bar(
    x_pos,
    aucs,
    yerr=stds,
    width=0.52,
    color=AZUL,
    edgecolor=AZUL,
    linewidth=1.5,
    capsize=7,
    error_kw={"ecolor": AZUL, "elinewidth": 2.0, "capthick": 2.0},
)

for idx, (val, sd) in enumerate(zip(aucs, stds)):
    ax.text(
        x_pos[idx],
        val + sd + 0.008,
        f"{val:.4f}\n±{sd:.4f}",
        ha="center",
        va="bottom",
        color=AZUL,
        fontsize=15,
        fontweight="bold",
    )

resaltar(barras, idx_mejor)

y_min = max(0.0, float(np.min(aucs - stds)) - 0.06)
y_max = min(1.0, float(np.max(aucs + stds)) + 0.07)
ax.set_ylim(y_min, y_max)
ax.set_xticks(x_pos)
ax.set_xticklabels([f"C = {c}" for c in etiquetas_c])
ax.set_xlabel("Parámetro de regularización C (SVM RBF)")
ax.set_ylabel("ROC-AUC de validación (5-fold CV)")
ax.set_title("Diagnóstico rejilla SVM (RBF): ROC-AUC de validación por C", pad=20)

plt.tight_layout()
fig.savefig(RUTA_FIG)
plt.close(fig)

print("\n" + "=" * 88, flush=True)
print(f"Mejor C según AUC de validación: C={df_res.loc[idx_mejor, 'C']} "
      f"(AUC={df_res.loc[idx_mejor, 'auc_validacion']:.4f} ± {df_res.loc[idx_mejor, 'auc_validacion_std']:.4f})", flush=True)
print(f"CSV exportado a:    {RUTA_CSV}", flush=True)
print(f"Figura exportada a: {RUTA_FIG}", flush=True)
print("=" * 88, flush=True)
