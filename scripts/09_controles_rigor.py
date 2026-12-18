"""Fase V: Controles de rigor del modelo candidato HistGradientBoostingClassifier (AN74202)."""

from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    QuantileTransformer,
    StandardScaler,
)

# Verificar disponibilidad de imbalanced-learn para submuestreo y SMOTE-NC
try:
    from imblearn.over_sampling import SMOTENC
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.under_sampling import RandomUnderSampler

    IMBLEARN_DISPONIBLE = True
except ImportError:
    IMBLEARN_DISPONIBLE = False

# Asegurar importación de módulos locales desde scripts/
RUTA_SCRIPTS = Path(__file__).resolve().parent
if str(RUTA_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(RUTA_SCRIPTS))

from preprocesador import (
    SEMILLA,
    VARIABLE_OBJETIVO,
    VARS_BINARIAS,
    VARS_LOG,
    VARS_NOMINALES,
    VARS_QUANTILE,
    VARS_SOLO_ESCALA,
    construir_preprocesador,
)

# =========================================================================
# 1. Configuración de rutas, partición estratificada y candidato ganador
# =========================================================================
RAIZ_PROYECTO = RUTA_SCRIPTS.parent
RUTA_MATRIZ = RAIZ_PROYECTO / "datos" / "matriz_modelado.parquet"
RUTA_DATOS_CRUDOS = RAIZ_PROYECTO / "ARCHIVO" / "Training_data.csv"
RUTA_REPORTES = RAIZ_PROYECTO / "reportes"
RUTA_REPORTES.mkdir(parents=True, exist_ok=True)

# Hiperparámetros ganadores de HistGradientBoostingClassifier en la Directiva 11
PARAMS_GANADOR = {
    "learning_rate": 0.1,
    "max_depth": 5,
    "max_iter": 200,
    "early_stopping": True,
    "random_state": SEMILLA,
}

# Lectura de la matriz saneada y repetición exacta de la partición 80/20
df = pd.read_parquet(RUTA_MATRIZ)
X = df.drop(columns=[VARIABLE_OBJETIVO])
y = df[VARIABLE_OBJETIVO]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=SEMILLA,
)

tasa_base_train = float(y_train.mean())
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
SCORING = {
    "auc": "roc_auc",
    "recall": "recall",
    "precision": "precision",
    "ap": "average_precision",
}

print("=" * 88)
print("FASE V - CONTROLES DE RIGOR DEL CANDIDATO (HistGradientBoostingClassifier)")
print("=" * 88)
print(
    f"Entrenamiento: {len(X_train):,} filas | tasa base = {tasa_base_train * 100:.4f}% | "
    f"Hiperparámetros: learning_rate=0.1, max_depth=5, max_iter=200, early_stopping=True"
)
print(f"imbalanced-learn disponible: {IMBLEARN_DISPONIBLE}")

# =========================================================================
# 2. Control 1: Comparación de estrategias de balanceo en 5-fold CV
# =========================================================================
print("\n" + "-" * 88)
print("1. CONTROL DE BALANCEO (DENTRO DE CADA PLIEGUE)")
print("-" * 88)

estrategias_balanceo = [
    (
        "(a) Sin balanceo",
        Pipeline(
            steps=[
                ("preprocesador", construir_preprocesador(random_state=SEMILLA)),
                ("modelo", HistGradientBoostingClassifier(class_weight=None, **PARAMS_GANADOR)),
            ]
        ),
    ),
    (
        "(b) class_weight='balanced'",
        Pipeline(
            steps=[
                ("preprocesador", construir_preprocesador(random_state=SEMILLA)),
                ("modelo", HistGradientBoostingClassifier(class_weight="balanced", **PARAMS_GANADOR)),
            ]
        ),
    ),
]

if IMBLEARN_DISPONIBLE:
    estrategias_balanceo.append(
        (
            "(c) Submuestreo aleatorio (RandomUnderSampler)",
            ImbPipeline(
                steps=[
                    ("preprocesador", construir_preprocesador(random_state=SEMILLA)),
                    ("balanceador", RandomUnderSampler(random_state=SEMILLA)),
                    ("modelo", HistGradientBoostingClassifier(class_weight=None, **PARAMS_GANADOR)),
                ]
            ),
        )
    )
    # Tras construir_preprocesador(): cols 0..3 son numéricas continuas y cols 4..15 son binarias/OHE
    indices_categoricas_post = list(range(4, 16))
    estrategias_balanceo.append(
        (
            "(d) SMOTE-NC dentro de cada pliegue",
            ImbPipeline(
                steps=[
                    ("preprocesador", construir_preprocesador(random_state=SEMILLA)),
                    (
                        "balanceador",
                        SMOTENC(
                            categorical_features=indices_categoricas_post,
                            random_state=SEMILLA,
                        ),
                    ),
                    ("modelo", HistGradientBoostingClassifier(class_weight=None, **PARAMS_GANADOR)),
                ]
            ),
        )
    )
else:
    print("AVISO: imblearn no está instalado; se omiten (c) submuestreo y (d) SMOTE-NC.")

resultados_balanceo = []
referencia_limpia_cv = None

for nombre_est, pipe_est in estrategias_balanceo:
    t0 = time.perf_counter()
    res_cv = cross_validate(
        estimator=pipe_est,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring=SCORING,
        return_train_score=True,
        n_jobs=-1,
    )
    dur = time.perf_counter() - t0

    auc_tr = float(np.mean(res_cv["train_auc"]))
    auc_v = float(np.mean(res_cv["test_auc"]))
    auc_v_sd = float(np.std(res_cv["test_auc"], ddof=0))
    rec_v = float(np.mean(res_cv["test_recall"]))
    rec_v_sd = float(np.std(res_cv["test_recall"], ddof=0))
    prec_v = float(np.mean(res_cv["test_precision"]))
    prec_v_sd = float(np.std(res_cv["test_precision"], ddof=0))
    ap_v = float(np.mean(res_cv["test_ap"]))
    ap_v_sd = float(np.std(res_cv["test_ap"], ddof=0))

    fila = {
        "estrategia": nombre_est,
        "roc_auc_val": round(auc_v, 6),
        "roc_auc_val_std": round(auc_v_sd, 6),
        "recall_val": round(rec_v, 6),
        "recall_val_std": round(rec_v_sd, 6),
        "precision_val": round(prec_v, 6),
        "precision_val_std": round(prec_v_sd, 6),
        "pr_auc_val": round(ap_v, 6),
        "pr_auc_val_std": round(ap_v_sd, 6),
        "roc_auc_train": round(auc_tr, 6),
        "brecha_auc": round(auc_tr - auc_v, 6),
        "tiempo_s": round(dur, 2),
    }
    resultados_balanceo.append(fila)

    if nombre_est == "(b) class_weight='balanced'":
        referencia_limpia_cv = fila

    print(
        f"  {nombre_est:48s} | AUC={auc_v:.4f} | Recall={rec_v:.4f} | "
        f"Precisión={prec_v:.4f} | PR-AUC={ap_v:.4f} | Brecha={auc_tr - auc_v:+.4f} ({dur:.1f}s)"
    )

df_balanceo = pd.DataFrame(resultados_balanceo)
ruta_balanceo_csv = RUTA_REPORTES / "09_balanceo.csv"
df_balanceo.to_csv(ruta_balanceo_csv, index=False, encoding="utf-8-sig")

# =========================================================================
# 3. Control 2: Prueba de etiquetas permutadas (control de señal espuria)
# =========================================================================
print("\n" + "-" * 88)
print("2. CONTROL DE ETIQUETAS PERMUTADAS (np.random.default_rng(42).permutation)")
print("-" * 88)

rng = np.random.default_rng(SEMILLA)
y_train_permutada = pd.Series(
    rng.permutation(y_train.to_numpy()),
    index=y_train.index,
    name=VARIABLE_OBJETIVO,
)

pipe_permutado = Pipeline(
    steps=[
        ("preprocesador", construir_preprocesador(random_state=SEMILLA)),
        ("modelo", HistGradientBoostingClassifier(class_weight="balanced", **PARAMS_GANADOR)),
    ]
)

res_perm = cross_validate(
    estimator=pipe_permutado,
    X=X_train,
    y=y_train_permutada,
    cv=cv,
    scoring=SCORING,
    return_train_score=True,
    n_jobs=-1,
)

auc_perm = float(np.mean(res_perm["test_auc"]))
auc_perm_sd = float(np.std(res_perm["test_auc"], ddof=0))
ap_perm = float(np.mean(res_perm["test_ap"]))
ap_perm_sd = float(np.std(res_perm["test_ap"], ddof=0))
rec_perm = float(np.mean(res_perm["test_recall"]))
prec_perm = float(np.mean(res_perm["test_precision"]))

filas_permutadas = [
    {
        "escenario": "Etiquetas reales (candidato ganador)",
        "roc_auc_val": referencia_limpia_cv["roc_auc_val"],
        "roc_auc_val_std": referencia_limpia_cv["roc_auc_val_std"],
        "pr_auc_val": referencia_limpia_cv["pr_auc_val"],
        "pr_auc_val_std": referencia_limpia_cv["pr_auc_val_std"],
        "tasa_base_fuga": round(tasa_base_train, 6),
        "roc_auc_azar": 0.5,
        "diferencia_pr_auc_vs_tasa_base": round(referencia_limpia_cv["pr_auc_val"] - tasa_base_train, 6),
        "recall_val": referencia_limpia_cv["recall_val"],
        "precision_val": referencia_limpia_cv["precision_val"],
    },
    {
        "escenario": "Etiquetas permutadas (control nulo)",
        "roc_auc_val": round(auc_perm, 6),
        "roc_auc_val_std": round(auc_perm_sd, 6),
        "pr_auc_val": round(ap_perm, 6),
        "pr_auc_val_std": round(ap_perm_sd, 6),
        "tasa_base_fuga": round(tasa_base_train, 6),
        "roc_auc_azar": 0.5,
        "diferencia_pr_auc_vs_tasa_base": round(ap_perm - tasa_base_train, 6),
        "recall_val": round(rec_perm, 6),
        "precision_val": round(prec_perm, 6),
    },
]

df_permutadas = pd.DataFrame(filas_permutadas)
ruta_permutadas_csv = RUTA_REPORTES / "09_etiquetas_permutadas.csv"
df_permutadas.to_csv(ruta_permutadas_csv, index=False, encoding="utf-8-sig")

print(
    f"  Etiquetas reales:     ROC-AUC={referencia_limpia_cv['roc_auc_val']:.4f} | "
    f"PR-AUC={referencia_limpia_cv['pr_auc_val']:.4f} (tasa base={tasa_base_train:.4f})"
)
print(
    f"  Etiquetas permutadas: ROC-AUC={auc_perm:.4f} ± {auc_perm_sd:.4f} (azar=0.5000) | "
    f"PR-AUC={ap_perm:.4f} ± {ap_perm_sd:.4f} (diferencia vs tasa base={ap_perm - tasa_base_train:+.4f})"
)

# =========================================================================
# 4. Control 3: Contraste de fuga (ESCENARIO CONTAMINADO — solo evidencia)
# =========================================================================
print("\n" + "-" * 88)
print("3. CONTRASTE DE FUGA: ESCENARIO CONTAMINADO — solo evidencia")
print("-" * 88)

# Reconstruir la matriz saneada con el mismo orden determinístico para extraer las 3 variables excluidas
df_crudo = pd.read_csv(RUTA_DATOS_CRUDOS, encoding="utf-8-sig", dtype={"custid": str})
for col_f in ["created", "firstorder", "lastorder"]:
    serie_txt = df_crudo[col_f].astype("string").str.strip()
    mask_cent = serie_txt.isin(["1/0/00", "1/1/04"])
    df_crudo[col_f] = pd.to_datetime(serie_txt, format="%d/%m/%y", errors="coerce").mask(mask_cent, pd.NaT)

conteo_id = df_crudo["custid"].value_counts()
ids_dup = conteo_id[conteo_id > 1].index
etiquetas_id = df_crudo.groupby("custid")["retained"].transform("nunique")
mask_contrad = df_crudo["custid"].isin(ids_dup) & (etiquetas_id > 1)

df_fuga = df_crudo.loc[~mask_contrad].copy()
df_fuga = df_fuga.sort_values(by="created", ascending=True, kind="mergesort")
df_fuga = df_fuga.drop_duplicates(subset=["custid"], keep="last")
df_fuga = df_fuga.sort_index().reset_index(drop=True)

FECHA_REFERENCIA = pd.Timestamp("2018-01-16")
df_fuga["churn"] = (1 - df_fuga["retained"]).astype("int64")
df_fuga["antiguedad_dias"] = (FECHA_REFERENCIA - df_fuga["created"]).dt.days.astype("float64")
df_fuga["dias_a_1a_compra"] = (df_fuga["firstorder"] - df_fuga["created"]).dt.days.astype("float64").clip(lower=0.0)

assert len(df_fuga) == len(df) and (df_fuga["churn"].to_numpy() == y.to_numpy()).all(), (
    "Desalineación de filas al reconstruir el escenario de contraste de fuga."
)

VARS_FUGA = ["numberofemails", "emailopentate", "emailclickrate"]
columnas_contaminadas = (
    VARS_LOG + VARS_QUANTILE + VARS_SOLO_ESCALA + VARS_NOMINALES + VARS_BINARIAS + VARS_FUGA
)
X_contam = df_fuga[columnas_contaminadas].copy()
y_contam = df_fuga[VARIABLE_OBJETIVO]

X_contam_train, _, y_contam_train, _ = train_test_split(
    X_contam,
    y_contam,
    test_size=0.20,
    stratify=y_contam,
    random_state=SEMILLA,
)

# Preprocesador equivalente agregando log1p + Z-Score para las 3 variables de fuga
preprocesador_contam = ColumnTransformer(
    transformers=[
        (
            "num_log",
            Pipeline(
                steps=[
                    ("imputador", SimpleImputer(strategy="median")),
                    ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                    ("escalador", StandardScaler()),
                ]
            ),
            VARS_LOG,
        ),
        (
            "num_cuantil",
            Pipeline(
                steps=[
                    (
                        "cuantil",
                        QuantileTransformer(
                            output_distribution="normal",
                            n_quantiles=1000,
                            random_state=SEMILLA,
                        ),
                    ),
                    ("escalador", StandardScaler()),
                ]
            ),
            VARS_QUANTILE,
        ),
        ("num_escala", Pipeline(steps=[("escalador", StandardScaler())]), VARS_SOLO_ESCALA),
        (
            "nominales_ohe",
            OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
            VARS_NOMINALES,
        ),
        ("binarias", "passthrough", VARS_BINARIAS),
        (
            "fuga_log_zscore",
            Pipeline(
                steps=[
                    ("imputador", SimpleImputer(strategy="median")),
                    ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                    ("escalador", StandardScaler()),
                ]
            ),
            VARS_FUGA,
        ),
    ],
    remainder="drop",
    verbose_feature_names_out=False,
)

pipe_contaminado = Pipeline(
    steps=[
        ("preprocesador", preprocesador_contam),
        ("modelo", HistGradientBoostingClassifier(class_weight="balanced", **PARAMS_GANADOR)),
    ]
)

res_contam = cross_validate(
    estimator=pipe_contaminado,
    X=X_contam_train,
    y=y_contam_train,
    cv=cv,
    scoring=SCORING,
    return_train_score=True,
    n_jobs=-1,
)

auc_c_tr = float(np.mean(res_contam["train_auc"]))
auc_c_v = float(np.mean(res_contam["test_auc"]))
auc_c_v_sd = float(np.std(res_contam["test_auc"], ddof=0))
rec_c_v = float(np.mean(res_contam["test_recall"]))
rec_c_v_sd = float(np.std(res_contam["test_recall"], ddof=0))
prec_c_v = float(np.mean(res_contam["test_precision"]))
ap_c_v = float(np.mean(res_contam["test_ap"]))

filas_contraste = [
    {
        "escenario": "ESCENARIO LIMPIO (sin variables de fuga)",
        "variables_fuga_incluidas": "Ninguna",
        "roc_auc_val": referencia_limpia_cv["roc_auc_val"],
        "roc_auc_val_std": referencia_limpia_cv["roc_auc_val_std"],
        "recall_val": referencia_limpia_cv["recall_val"],
        "recall_val_std": referencia_limpia_cv["recall_val_std"],
        "precision_val": referencia_limpia_cv["precision_val"],
        "pr_auc_val": referencia_limpia_cv["pr_auc_val"],
        "roc_auc_train": referencia_limpia_cv["roc_auc_train"],
        "brecha_auc": referencia_limpia_cv["brecha_auc"],
    },
    {
        "escenario": "ESCENARIO CONTAMINADO — solo evidencia",
        "variables_fuga_incluidas": ", ".join(VARS_FUGA),
        "roc_auc_val": round(auc_c_v, 6),
        "roc_auc_val_std": round(auc_c_v_sd, 6),
        "recall_val": round(rec_c_v, 6),
        "recall_val_std": round(rec_c_v_sd, 6),
        "precision_val": round(prec_c_v, 6),
        "pr_auc_val": round(ap_c_v, 6),
        "roc_auc_train": round(auc_c_tr, 6),
        "brecha_auc": round(auc_c_tr - auc_c_v, 6),
    },
]

df_contraste = pd.DataFrame(filas_contraste)
ruta_contraste_csv = RUTA_REPORTES / "09_contraste_fuga.csv"
df_contraste.to_csv(ruta_contraste_csv, index=False, encoding="utf-8-sig")

print(
    f"  ESCENARIO LIMPIO (referencia):         ROC-AUC={referencia_limpia_cv['roc_auc_val']:.4f} | "
    f"Recall={referencia_limpia_cv['recall_val']:.4f} | PR-AUC={referencia_limpia_cv['pr_auc_val']:.4f}"
)
print(
    f"  ESCENARIO CONTAMINADO — solo evidencia: ROC-AUC={auc_c_v:.4f} ± {auc_c_v_sd:.4f} | "
    f"Recall={rec_c_v:.4f} ± {rec_c_v_sd:.4f} | PR-AUC={ap_c_v:.4f} | "
    f"Inflación AUC={auc_c_v - referencia_limpia_cv['roc_auc_val']:+.4f}"
)

print("\nExportaciones generadas:")
print(f"  - Control de balanceo:           {ruta_balanceo_csv}")
print(f"  - Control de etiquetas permut.:  {ruta_permutadas_csv}")
print(f"  - Contraste de fuga:             {ruta_contraste_csv}")
print("=" * 88)
