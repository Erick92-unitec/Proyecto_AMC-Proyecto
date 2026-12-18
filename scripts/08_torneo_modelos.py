"""Fase V: Torneo de modelos con validación cruzada estratificada y GridSearchCV (AN74202)."""

from pathlib import Path
import sys
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

# Asegurar importación de módulos locales desde scripts/
RUTA_SCRIPTS = Path(__file__).resolve().parent
if str(RUTA_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(RUTA_SCRIPTS))

from estilo_unitec import aplicar_estilo, AZUL
from preprocesador import SEMILLA, VARIABLE_OBJETIVO, construir_preprocesador

# Aplicar estilo gráfico institucional UNITEC (18 pt negrita, sin cuadrícula, 300 DPI)
aplicar_estilo()

# =========================================================================
# 1. Configuración de rutas, partición estratificada y validación cruzada
# =========================================================================
RAIZ_PROYECTO = RUTA_SCRIPTS.parent
RUTA_MATRIZ = RAIZ_PROYECTO / "datos" / "matriz_modelado.parquet"
RUTA_REPORTES = RAIZ_PROYECTO / "reportes"
RUTA_FIGURAS = RUTA_REPORTES / "figuras" / "avance2"
RUTA_MODELOS = RAIZ_PROYECTO / "modelos"

RUTA_REPORTES.mkdir(parents=True, exist_ok=True)
RUTA_FIGURAS.mkdir(parents=True, exist_ok=True)
RUTA_MODELOS.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(RUTA_MATRIZ)
X = df.drop(columns=[VARIABLE_OBJETIVO])
y = df[VARIABLE_OBJETIVO]

# Misma partición estratificada 80/20 de la Directiva 10 (prueba queda intacta)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=SEMILLA,
)

tasa_base_train = float(y_train.mean())

# Esquema único de validación cruzada para todos los competidores
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
SCORING = {
    "auc": "roc_auc",
    "recall": "recall",
    "ap": "average_precision",
}

print("=" * 88)
print("FASE V - TORNEO DE MODELOS CON VALIDACIÓN CRUZADA Y GRIDSEARCHCV (AN74202)")
print("=" * 88)
print(
    f"Entrenamiento: {len(X_train):,} filas | tasa base de fuga = {tasa_base_train * 100:.4f}% "
    f"| Prueba reservada: {len(X_test):,} filas"
)
print("Validación cruzada: StratifiedKFold(n_splits=5, shuffle=True, random_state=42)")
print("Métricas: ROC-AUC (criterio de refit), Recall y PR-AUC (average_precision)")

# =========================================================================
# 2. Definición de pipelines y rejillas de hiperparámetros
# =========================================================================
competidores_grid = [
    {
        "nombre": "Regresión Logística",
        "archivo_rejilla": "08_rejilla_regresion_logistica.csv",
        "estimador": LogisticRegression(
            class_weight="balanced",
            max_iter=3000,
            random_state=SEMILLA,
        ),
        "rejilla": {
            "modelo__C": [0.01, 0.1, 1, 10],
        },
    },
    {
        "nombre": "Random Forest",
        "archivo_rejilla": "08_rejilla_random_forest.csv",
        "estimador": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            n_jobs=-1,
            random_state=SEMILLA,
        ),
        "rejilla": {
            "modelo__max_depth": [6, 10, 14],
            "modelo__min_samples_leaf": [5, 20],
        },
    },
    {
        "nombre": "HistGradientBoosting",
        "archivo_rejilla": "08_rejilla_hist_gradient_boosting.csv",
        "estimador": HistGradientBoostingClassifier(
            class_weight="balanced",
            early_stopping=True,
            random_state=SEMILLA,
        ),
        "rejilla": {
            "modelo__learning_rate": [0.05, 0.1],
            "modelo__max_depth": [3, 5],
            "modelo__max_iter": [200, 400],
        },
    },
]

resultados_torneo = []
mejores_estimadores = {}

# =========================================================================
# 3. Ejecución de GridSearchCV para los tres primeros modelos
# =========================================================================
for comp in competidores_grid:
    nombre = comp["nombre"]
    print("\n" + "-" * 88)
    print(f"Ajustando {nombre} mediante GridSearchCV...")
    t_inicio = time.perf_counter()

    pipe = Pipeline(
        steps=[
            ("preprocesador", construir_preprocesador(random_state=SEMILLA)),
            ("modelo", comp["estimador"]),
        ]
    )

    busqueda = GridSearchCV(
        estimator=pipe,
        param_grid=comp["rejilla"],
        scoring=SCORING,
        refit="auc",
        cv=cv,
        return_train_score=True,
        n_jobs=-1,
    )
    busqueda.fit(X_train, y_train)
    duracion_s = time.perf_counter() - t_inicio

    # Exportar resultados completos de la rejilla
    df_cv = pd.DataFrame(busqueda.cv_results_)
    cols_params = [c for c in df_cv.columns if c.startswith("param_modelo__")]

    tabla_rejilla = pd.DataFrame()
    tabla_rejilla["ranking_auc"] = df_cv["rank_test_auc"]
    for col_p in cols_params:
        nombre_limpio = col_p.replace("param_modelo__", "")
        tabla_rejilla[nombre_limpio] = df_cv[col_p]

    tabla_rejilla["auc_entrenamiento"] = df_cv["mean_train_auc"].round(6)
    tabla_rejilla["auc_entrenamiento_std"] = df_cv["std_train_auc"].round(6)
    tabla_rejilla["auc_validacion"] = df_cv["mean_test_auc"].round(6)
    tabla_rejilla["auc_validacion_std"] = df_cv["std_test_auc"].round(6)
    tabla_rejilla["brecha_auc"] = (df_cv["mean_train_auc"] - df_cv["mean_test_auc"]).round(6)
    tabla_rejilla["recall_validacion"] = df_cv["mean_test_recall"].round(6)
    tabla_rejilla["pr_auc_validacion"] = df_cv["mean_test_ap"].round(6)
    tabla_rejilla["tiempo_medio_ajuste_s"] = df_cv["mean_fit_time"].round(3)

    tabla_rejilla = tabla_rejilla.sort_values(by="ranking_auc", ascending=True).reset_index(drop=True)
    ruta_rejilla = RUTA_REPORTES / comp["archivo_rejilla"]
    tabla_rejilla.to_csv(ruta_rejilla, index=False, encoding="utf-8-sig")

    # Extraer métricas del mejor índice según ROC-AUC de validación
    idx_mejor = busqueda.best_index_
    auc_train_m = float(df_cv.loc[idx_mejor, "mean_train_auc"])
    auc_val_m = float(df_cv.loc[idx_mejor, "mean_test_auc"])
    auc_val_sd = float(df_cv.loc[idx_mejor, "std_test_auc"])
    recall_m = float(df_cv.loc[idx_mejor, "mean_test_recall"])
    recall_sd = float(df_cv.loc[idx_mejor, "std_test_recall"])
    ap_m = float(df_cv.loc[idx_mejor, "mean_test_ap"])
    ap_sd = float(df_cv.loc[idx_mejor, "std_test_ap"])
    brecha_m = auc_train_m - auc_val_m

    params_limpios = {
        k.replace("modelo__", ""): v for k, v in busqueda.best_params_.items()
    }
    params_texto = ", ".join(f"{k}={v}" for k, v in params_limpios.items())

    mejores_estimadores[nombre] = busqueda.best_estimator_
    resultados_torneo.append(
        {
            "modelo": nombre,
            "mejores_hiperparametros": params_texto,
            "auc_entrenamiento": round(auc_train_m, 6),
            "auc_validacion": round(auc_val_m, 6),
            "auc_validacion_std": round(auc_val_sd, 6),
            "auc_validacion_fmt": f"{auc_val_m:.4f} ± {auc_val_sd:.4f}",
            "recall_validacion": round(recall_m, 6),
            "recall_validacion_std": round(recall_sd, 6),
            "recall_validacion_fmt": f"{recall_m:.4f} ± {recall_sd:.4f}",
            "pr_auc_validacion": round(ap_m, 6),
            "pr_auc_validacion_std": round(ap_sd, 6),
            "pr_auc_validacion_fmt": f"{ap_m:.4f} ± {ap_sd:.4f}",
            "brecha_auc": round(brecha_m, 6),
            "tiempo_s": round(duracion_s, 2),
        }
    )

    print(f"  Mejores hiperparámetros: {params_texto}")
    print(
        f"  AUC train={auc_train_m:.4f} | AUC val={auc_val_m:.4f} ± {auc_val_sd:.4f} | "
        f"Brecha={brecha_m:+.4f} | Recall={recall_m:.4f} ± {recall_sd:.4f} | "
        f"PR-AUC={ap_m:.4f} | Tiempo={duracion_s:.1f}s"
    )
    print(f"  Rejilla exportada a: {ruta_rejilla}")

# =========================================================================
# 4. Evaluación de SVM con kernel RBF mediante cross_validate (sin rejilla)
# =========================================================================
print("\n" + "-" * 88)
print("Evaluando SVM (RBF) mediante cross_validate (C=1.0, gamma='scale', sin rejilla)...")
t_inicio_svm = time.perf_counter()

pipe_svm = Pipeline(
    steps=[
        ("preprocesador", construir_preprocesador(random_state=SEMILLA)),
        (
            "modelo",
            SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight="balanced",
                random_state=SEMILLA,
            ),
        ),
    ]
)

cv_svm = cross_validate(
    estimator=pipe_svm,
    X=X_train,
    y=y_train,
    cv=cv,
    scoring=SCORING,
    return_train_score=True,
    n_jobs=-1,
)

# Ajustar en todo el conjunto de entrenamiento para conservar el candidato en joblib
pipe_svm.fit(X_train, y_train)
duracion_svm_s = time.perf_counter() - t_inicio_svm

auc_train_svm = float(np.mean(cv_svm["train_auc"]))
auc_val_svm = float(np.mean(cv_svm["test_auc"]))
auc_val_svm_sd = float(np.std(cv_svm["test_auc"], ddof=0))
recall_svm = float(np.mean(cv_svm["test_recall"]))
recall_svm_sd = float(np.std(cv_svm["test_recall"], ddof=0))
ap_svm = float(np.mean(cv_svm["test_ap"]))
ap_svm_sd = float(np.std(cv_svm["test_ap"], ddof=0))
brecha_svm = auc_train_svm - auc_val_svm

mejores_estimadores["SVM (RBF)"] = pipe_svm
resultados_torneo.append(
    {
        "modelo": "SVM (RBF)",
        "mejores_hiperparametros": "C=1.0, gamma='scale' (sin rejilla)",
        "auc_entrenamiento": round(auc_train_svm, 6),
        "auc_validacion": round(auc_val_svm, 6),
        "auc_validacion_std": round(auc_val_svm_sd, 6),
        "auc_validacion_fmt": f"{auc_val_svm:.4f} ± {auc_val_svm_sd:.4f}",
        "recall_validacion": round(recall_svm, 6),
        "recall_validacion_std": round(recall_svm_sd, 6),
        "recall_validacion_fmt": f"{recall_svm:.4f} ± {recall_svm_sd:.4f}",
        "pr_auc_validacion": round(ap_svm, 6),
        "pr_auc_validacion_std": round(ap_svm_sd, 6),
        "pr_auc_validacion_fmt": f"{ap_svm:.4f} ± {ap_svm_sd:.4f}",
        "brecha_auc": round(brecha_svm, 6),
        "tiempo_s": round(duracion_svm_s, 2),
    }
)

print(
    f"  AUC train={auc_train_svm:.4f} | AUC val={auc_val_svm:.4f} ± {auc_val_svm_sd:.4f} | "
    f"Brecha={brecha_svm:+.4f} | Recall={recall_svm:.4f} ± {recall_svm_sd:.4f} | "
    f"PR-AUC={ap_svm:.4f} | Tiempo={duracion_svm_s:.1f}s"
)

# =========================================================================
# 5. Exportación de tabla comparativa del torneo y modelos candidatos
# =========================================================================
df_torneo = pd.DataFrame(resultados_torneo).sort_values(
    by="auc_validacion", ascending=False
).reset_index(drop=True)

ruta_torneo_csv = RUTA_REPORTES / "08_torneo_cv.csv"
df_torneo.to_csv(ruta_torneo_csv, index=False, encoding="utf-8-sig")

ruta_joblib = RUTA_MODELOS / "torneo_candidatos.joblib"
joblib.dump(mejores_estimadores, ruta_joblib)

print("\n" + "=" * 88)
print("RESUMEN COMPARATIVO DEL TORNEO EN VALIDACIÓN CRUZADA (5-FOLD)")
print("=" * 88)
for _, fila in df_torneo.iterrows():
    print(
        f"  {fila['modelo']:22s} | AUC val={fila['auc_validacion_fmt']} | "
        f"Recall={fila['recall_validacion_fmt']} | PR-AUC={fila['pr_auc_validacion_fmt']} | "
        f"Brecha={fila['brecha_auc']:+.4f}"
    )

# =========================================================================
# 6. Figura 08_eficiencias_cv.png (barras agrupadas de Recall y AUC de val.)
# =========================================================================
fig, ax = plt.subplots(figsize=(15, 8.5))

modelos_ordenados = df_torneo["modelo"].tolist()
recalls_val = df_torneo["recall_validacion"].to_numpy()
aucs_val = df_torneo["auc_validacion"].to_numpy()

x_pos = np.arange(len(modelos_ordenados))
ancho = 0.36

barras_recall = ax.bar(
    x_pos - ancho / 2,
    recalls_val,
    width=ancho,
    color="#8A9BA8",
    edgecolor=AZUL,
    linewidth=1.5,
    label="Recall (CV)",
)
barras_auc = ax.bar(
    x_pos + ancho / 2,
    aucs_val,
    width=ancho,
    color=AZUL,
    edgecolor=AZUL,
    linewidth=1.5,
    label="ROC-AUC (CV)",
)

ax.bar_label(barras_recall, fmt="%.3f", padding=5)
ax.bar_label(barras_auc, fmt="%.3f", padding=5)

# Línea de referencia en la tasa base de fuga del conjunto de entrenamiento
ax.axhline(
    tasa_base_train,
    color="#4A4A4A",
    linestyle="--",
    linewidth=2.5,
    label=f"Tasa base de fuga ({tasa_base_train:.3f})",
)

ax.set_xticks(x_pos)
ax.set_xticklabels(modelos_ordenados)
ax.set_ylabel("Desempeño promedio (5-fold CV)")
ax.set_xlabel("Modelos competidores")
ax.set_title("Torneo de modelos en validación cruzada: Recall vs ROC-AUC", pad=20)
ax.set_ylim(0.0, 1.05)
ax.legend(frameon=True, facecolor="white", edgecolor=AZUL, loc="upper right")

plt.tight_layout()
ruta_fig = RUTA_FIGURAS / "08_eficiencias_cv.png"
fig.savefig(ruta_fig)
plt.close(fig)

print("\nExportaciones generadas:")
print(f"  - Tabla del torneo CV:   {ruta_torneo_csv}")
print(f"  - Candidatos entrenados: {ruta_joblib}")
print(f"  - Figura eficiencias CV: {ruta_fig}")
print("=" * 88)
