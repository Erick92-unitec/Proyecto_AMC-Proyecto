"""
Directiva 15 · Congelamiento del pipeline campeón y model card (Avance 2, AN74202).

Qué hace este script:
  1. Reentrena el pipeline ganador (Gradient Boosted Trees + calibración isotónica)
     con todo el conjunto de entrenamiento y lo guarda en modelos/pipeline_campeon_v1.joblib
     junto con sus metadatos.
  2. Calcula la huella SHA-256 del .joblib y la escribe en modelos/pipeline_campeon_v1.sha256.
  3. Prueba de reproducibilidad: recarga el archivo, predice el conjunto de prueba y verifica
     que la diferencia máxima con las probabilidades de la Directiva 14 sea menor que 0.001.
  4. Genera modelos/MODEL_CARD.md con valores leídos de los CSV de reportes/.
  5. Copia el .joblib, el .sha256, el MODEL_CARD.md y requirements_congelado.txt a evidencias/avance2/.

Ejecución (desde la raíz del proyecto, con el entorno activo):
  python scripts/12_congelar_pipeline.py

IMPORTANTE: después de este script no se reentrena ni se cambia el umbral.
"""

import glob
import hashlib
import json
import os
import platform
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

# Salida de consola en UTF-8 (tildes y símbolos en PowerShell)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ---------------------------------------------------------------------------
# 0. RUTAS Y CONSTANTES CONGELADAS
# ---------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent.parent
os.chdir(RAIZ)
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

SEMILLA = 42
FECHA_REF = "2018-01-16"            # constante usada para antiguedad_dias (Directiva 9)
TOLERANCIA = 0.001                   # diferencia máxima permitida en probabilidades
ETIQUETA = "churn"                   # churn = 1 - retained

# Hiperparámetros del ganador según la Tabla 4 del equipo (Directiva 11)
HIPERPARAMETROS = {"learning_rate": 0.1, "max_depth": 5, "max_iter": 200}

VARIABLES = {
    "numericas_log1p_z": ["avgordersize", "dias_a_1a_compra"],
    "numerica_rango_z": ["orderfrequency"],
    "numerica_z": ["antiguedad_dias"],
    "nominales_onehot": ["city", "favoriteday"],
    "binarias": ["paperlesscommunication", "automaticrefill", "doorstepdelivery"],
}
ENTRADAS = [v for grupo in VARIABLES.values() for v in grupo]
EXCLUIDAS = {
    "custid": "Identificador sin poder predictivo",
    "numberofemails": "Fuga de información (Avance 1)",
    "emailopentate": "Fuga de información (cero estructural)",
    "emailclickrate": "Fuga de información (cero estructural)",
    "lastorder": "Posterior a la ventana de observación",
    "created / firstorder": "Reemplazadas por antiguedad_dias y dias_a_1a_compra",
}

RUTA_MATRIZ = RAIZ / "datos" / "matriz_modelado.parquet"
RUTA_CRUDO = RAIZ / "ARCHIVO" / "Training_data.csv"
RUTA_MODELO = RAIZ / "modelos" / "pipeline_campeon_v1.joblib"
RUTA_HASH = RAIZ / "modelos" / "pipeline_campeon_v1.sha256"
RUTA_CARD = RAIZ / "modelos" / "MODEL_CARD.md"
RUTA_REQ = RAIZ / "requirements_congelado.txt"
RUTA_EVID = RAIZ / "evidencias" / "avance2"
RUTA_CAL = RAIZ / "reportes" / "11_calibracion.csv"
RUTA_COS = RAIZ / "reportes" / "11_costos.csv"
RUTA_TORNEO = RAIZ / "reportes" / "08_torneo_cv.csv"
RUTA_TRIB = RAIZ / "reportes" / "10_tribunal_metricas.csv"

(RAIZ / "modelos").mkdir(exist_ok=True)
RUTA_EVID.mkdir(parents=True, exist_ok=True)


def sha256(ruta):
    """Huella SHA-256 de un archivo, en mayúsculas."""
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest().upper()


def leer_csv(ruta):
    """Lee un CSV de reportes/ (UTF-8 con BOM) o devuelve None si no existe."""
    return pd.read_csv(ruta, encoding="utf-8-sig") if Path(ruta).exists() else None


def fila_que_contiene(df, texto):
    """Primera fila cuya primera columna contiene el texto (sin distinguir mayúsculas)."""
    col = df.columns[0]
    m = df[df[col].astype(str).str.lower().str.contains(texto.lower(), regex=False)]
    return m.iloc[0] if len(m) else None


def buscar_valor(fila, incluir, excluir=()):
    """Busca en una fila la primera columna cuyo nombre tenga todas las palabras de
    'incluir' y ninguna de 'excluir'. Admite celdas con formato '0.7324 ± 0.0039'."""
    if fila is None:
        return None, None
    for c in fila.index:
        n = c.lower()
        if all(p in n for p in incluir) and not any(p in n for p in excluir):
            v = fila[c]
            if isinstance(v, str) and "±" in v:
                a, b = v.split("±")
                return float(a), float(b)
            try:
                return float(v), None
            except (TypeError, ValueError):
                continue
    return None, None


def construir_pipeline():
    """Preprocesador de la Directiva 10 + ganador de la Directiva 11."""
    try:
        from scripts.preprocesador import construir_preprocesador
        prep = construir_preprocesador()
        origen = "scripts/preprocesador.py (Directiva 10)"
    except Exception as e:  # respaldo idéntico a la especificación de la guía
        print(f"[AVISO] No se pudo importar scripts/preprocesador.py ({e}). Se usa la especificación de la guía.")
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                           QuantileTransformer, StandardScaler)
        prep = ColumnTransformer([
            ("log", Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                              ("z", StandardScaler())]), VARIABLES["numericas_log1p_z"]),
            ("rank", Pipeline([("q", QuantileTransformer(output_distribution="normal", n_quantiles=1000,
                                                         random_state=SEMILLA)),
                               ("z", StandardScaler())]), VARIABLES["numerica_rango_z"]),
            ("z", StandardScaler(), VARIABLES["numerica_z"]),
            ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore"), VARIABLES["nominales_onehot"]),
            ("bin", "passthrough", VARIABLES["binarias"]),
        ], verbose_feature_names_out=False)
        origen = "especificación de la guía (respaldo)"
    modelo = HistGradientBoostingClassifier(class_weight="balanced", random_state=SEMILLA, **HIPERPARAMETROS)
    return Pipeline([("prep", prep), ("m", modelo)]), origen


# ---------------------------------------------------------------------------
# 1. DATOS Y PARTICIÓN (idéntica a las Directivas 10, 11 y 14)
# ---------------------------------------------------------------------------
print("=" * 70)
print("DIRECTIVA 15 · CONGELAMIENTO DEL PIPELINE CAMPEÓN")
print("=" * 70)

if RUTA_MATRIZ.exists():
    df = pd.read_parquet(RUTA_MATRIZ)
elif RUTA_MATRIZ.with_suffix(".csv").exists():
    RUTA_MATRIZ = RUTA_MATRIZ.with_suffix(".csv")
    df = pd.read_csv(RUTA_MATRIZ, encoding="utf-8-sig")
else:
    sys.exit(f"[ERROR] No existe {RUTA_MATRIZ}. Ejecute primero la Directiva 9.")
print(f"Matriz de modelado: {RUTA_MATRIZ.relative_to(RAIZ)} · {df.shape[0]:,} filas")
faltan = [c for c in ENTRADAS + [ETIQUETA] if c not in df.columns]
if faltan:
    sys.exit(f"[ERROR] Faltan columnas en {RUTA_MATRIZ.name}: {faltan}")

X, y = df[ENTRADAS], df[ETIQUETA].astype(int)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEMILLA)
print(f"Entrenamiento: {len(X_tr):,} filas (fuga {y_tr.mean():.4f}) · Prueba: {len(X_te):,} filas (fuga {y_te.mean():.4f})")

# Confirmar hiperparámetros contra el candidato guardado en la Directiva 11 (si existe)
ruta_cand = RAIZ / "modelos" / "torneo_candidatos.joblib"
if ruta_cand.exists():
    try:
        cand = joblib.load(ruta_cand)
        items = cand.items() if isinstance(cand, dict) else []
        for nombre, est in items:
            if any(k in str(nombre).lower() for k in ("gradient", "hist", "gb")):
                p = est.get_params()
                encontrados = {k: p.get(f"m__{k}", p.get(k)) for k in HIPERPARAMETROS}
                if encontrados != HIPERPARAMETROS:
                    print(f"[AVISO] Hiperparámetros del candidato guardado: {encontrados} · "
                          f"Este script usa: {HIPERPARAMETROS}. Verifique antes de congelar.")
                else:
                    print(f"Hiperparámetros confirmados con {ruta_cand.name}: {encontrados}")
                break
    except Exception as e:
        print(f"[AVISO] No se pudo leer {ruta_cand.name} para confirmar hiperparámetros ({e}).")

# Umbral operativo congelado: se LEE de la Directiva 14, no se recalcula
cal14 = leer_csv(RUTA_CAL)
if cal14 is None:
    sys.exit(f"[ERROR] No existe {RUTA_CAL}. Ejecute primero la Directiva 14.")
fila_op = fila_que_contiene(cal14, "operativo")
fila_050 = fila_que_contiene(cal14, "sin calibrar")
UMBRAL = float(fila_op["umbral"])
print(f"Umbral operativo congelado (leído de {RUTA_CAL.name}): {UMBRAL:.6f}")

# ---------------------------------------------------------------------------
# 2. REENTRENAR EL PIPELINE GANADOR CALIBRADO CON TODO EL ENTRENAMIENTO
# ---------------------------------------------------------------------------
pipe, origen_prep = construir_pipeline()
print(f"Preprocesador: {origen_prep}")
campeon = CalibratedClassifierCV(
    pipe, method="isotonic",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA),
)
print("Entrenando el pipeline campeón calibrado (puede tardar 1-2 minutos)...")
campeon.fit(X_tr, y_tr)
prob_memoria = campeon.predict_proba(X_te)[:, 1]

metadatos = {
    "version_modelo": "pipeline_campeon_v1",
    "fecha_congelamiento": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "etiqueta": "churn = 1 - retained (1 = fuga)",
    "variables_entrada": ENTRADAS,
    "transformaciones": VARIABLES,
    "variables_excluidas": EXCLUIDAS,
    "constantes": {"FECHA_REF": FECHA_REF},
    "algoritmo": "HistGradientBoostingClassifier(class_weight='balanced') + CalibratedClassifierCV(isotonic, cv=5)",
    "hiperparametros": HIPERPARAMETROS,
    "umbral_operativo": UMBRAL,
    "semilla": SEMILLA,
    "particion": "train_test_split(test_size=0.20, stratify=y, random_state=42)",
    "version_python": platform.python_version(),
    "version_sklearn": sklearn.__version__,
    "version_pandas": pd.__version__,
    "version_numpy": np.__version__,
    "sha256_dato_crudo": sha256(RUTA_CRUDO) if RUTA_CRUDO.exists() else "no encontrado",
}
joblib.dump({"modelo": campeon, "metadatos": metadatos}, RUTA_MODELO)
print(f"Pipeline guardado: {RUTA_MODELO.relative_to(RAIZ)}")

# ---------------------------------------------------------------------------
# 3. HUELLA SHA-256 DEL .JOBLIB
# ---------------------------------------------------------------------------
huella = sha256(RUTA_MODELO)
RUTA_HASH.write_text(f"{huella}  {RUTA_MODELO.name}\n", encoding="utf-8")
print(f"SHA-256 del pipeline: {huella}")

# ---------------------------------------------------------------------------
# 4. PRUEBA DE REPRODUCIBILIDAD
# ---------------------------------------------------------------------------
print("-" * 70)
print("PRUEBA DE REPRODUCIBILIDAD")
paquete = joblib.load(RUTA_MODELO)
prob_recarga = paquete["modelo"].predict_proba(X_te)[:, 1]
dif_recarga = float(np.max(np.abs(prob_recarga - prob_memoria)))
print(f"a) Recarga del .joblib vs. modelo en memoria · diferencia máxima: {dif_recarga:.2e}")

# b) Contra la Directiva 14: probabilidades guardadas (si existen) o sus métricas
dif_d14 = None
archivos_prob = [p for p in glob.glob(str(RAIZ / "reportes" / "*11*prob*.csv")) +
                 glob.glob(str(RAIZ / "datos" / "*11*prob*.*"))]
if archivos_prob:
    ruta_p = Path(archivos_prob[0])
    pr = pd.read_parquet(ruta_p) if ruta_p.suffix == ".parquet" else pd.read_csv(ruta_p, encoding="utf-8-sig")
    col = next((c for c in pr.columns if "cal" in c.lower() and "prob" in c.lower()),
               next((c for c in pr.columns if "prob" in c.lower()), None))
    if col is not None and len(pr) == len(prob_recarga):
        dif_d14 = float(np.max(np.abs(pr[col].to_numpy() - prob_recarga)))
        print(f"b) Probabilidades de la Directiva 14 ({ruta_p.name}, columna '{col}') · diferencia máxima: {dif_d14:.2e}")

brier_nuevo = brier_score_loss(y_te, prob_recarga)
media_nueva = float(prob_recarga.mean())
tn, fp, fn, tp = confusion_matrix(y_te, (prob_recarga >= UMBRAL).astype(int)).ravel()
dif_brier = abs(brier_nuevo - float(fila_op["brier"]))
dif_media = abs(media_nueva - float(fila_op["probabilidad_media"]))
matriz_igual = (tn, fp, fn, tp) == tuple(int(fila_op[k]) for k in ("tn", "fp", "fn", "tp"))
print(f"c) Contra {RUTA_CAL.name}: Brier {brier_nuevo:.6f} vs {float(fila_op['brier']):.6f} (dif {dif_brier:.2e}) · "
      f"probabilidad media {media_nueva:.6f} vs {float(fila_op['probabilidad_media']):.6f} (dif {dif_media:.2e})")
print(f"   Matriz con umbral operativo: TN {tn} · FP {fp} · FN {fn} · TP {tp} · "
      f"{'IDÉNTICA' if matriz_igual else 'DISTINTA'} a la Directiva 14")

aprobado = dif_recarga < TOLERANCIA and dif_brier < TOLERANCIA and dif_media < TOLERANCIA and matriz_igual
if dif_d14 is not None:
    aprobado = aprobado and dif_d14 < TOLERANCIA
print(f"VEREDICTO DE REPRODUCIBILIDAD: {'APROBADO' if aprobado else 'RECHAZADO'} (tolerancia {TOLERANCIA})")
if not aprobado:
    print("[ALERTA] El pipeline congelado no reproduce la Directiva 14. Revise hiperparámetros, "
          "preprocesador y versión de librerías antes de entregar. No modifique el umbral.")

# ---------------------------------------------------------------------------
# 5. MODEL CARD (valores leídos de reportes/)
# ---------------------------------------------------------------------------
# Rango esperado de la métrica primaria: media ± 2 DE de la validación cruzada (Directiva 11)
torneo = leer_csv(RUTA_TORNEO)
fila_gb = None
if torneo is not None:
    for clave in ("gradient", "hist", "gb"):
        fila_gb = fila_que_contiene(torneo, clave)
        if fila_gb is not None:
            break
NO_DE = ("std", "_sd", "sd_", "desv", "_de", "de_", "±")
auc_cv, auc_de = buscar_valor(fila_gb, ["auc"], ("train", "entren", "pr", "ap") + NO_DE)
if auc_de is None:
    auc_de = next((v for v in [buscar_valor(fila_gb, ["auc", k], ("train", "entren", "pr_", "ap"))[0]
                               for k in ("std", "sd", "desv", "_de")] if v is not None), None)
rec_cv, rec_de = buscar_valor(fila_gb, ["recall"], ("train", "entren") + NO_DE)
if rec_de is None:
    rec_de = next((v for v in [buscar_valor(fila_gb, ["recall", k], ("train", "entren"))[0]
                               for k in ("std", "sd", "desv", "_de")] if v is not None), None)
pr_cv, _ = buscar_valor(fila_gb, ["ap"], ("train", "entren") + NO_DE)
if pr_cv is None:
    pr_cv, _ = buscar_valor(fila_gb, ["pr", "auc"], ("train", "entren") + NO_DE)
fuente_cv = f"reportes/{RUTA_TORNEO.name}"
if auc_cv is None or auc_de is None:
    print(f"[AVISO] No se identificaron AUC y DE del ganador en {RUTA_TORNEO.name}; "
          "se recalculan con la validación cruzada original (sin cambiar el modelo).")
    r = cross_validate(construir_pipeline()[0], X_tr, y_tr,
                       cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA),
                       scoring={"auc": "roc_auc", "rec": "recall", "ap": "average_precision"}, n_jobs=-1)
    auc_cv, auc_de = r["test_auc"].mean(), r["test_auc"].std(ddof=1)
    rec_cv, rec_de = r["test_rec"].mean(), r["test_rec"].std(ddof=1)
    pr_cv = r["test_ap"].mean()
    fuente_cv = "validación cruzada recalculada en este script"
rango = (auc_cv - 2 * auc_de, auc_cv + 2 * auc_de)

# AUC y PR-AUC de prueba del ganador (Directiva 13) y del modelo calibrado
trib = leer_csv(RUTA_TRIB)
fila_t = None
if trib is not None:
    for clave in ("gradient", "hist", "gb"):
        fila_t = fila_que_contiene(trib, clave)
        if fila_t is not None:
            break
auc_test, _ = buscar_valor(fila_t, ["auc"], ("pr", "ap"))
prauc_test, _ = buscar_valor(fila_t, ["pr", "auc"])
auc_cal = roc_auc_score(y_te, prob_recarga)
prauc_cal = average_precision_score(y_te, prob_recarga)

costos = leer_csv(RUTA_COS)
def costo(texto, campo):
    f = fila_que_contiene(costos, texto) if costos is not None else None
    return float(f[campo]) if f is not None else float("nan")

f = lambda v, d=4: "n/d" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:,.{d}f}"
tasa = float(y.mean())

card = f"""# Model card · pipeline_campeon_v1

**Proyecto:** Retención de clientes (Training_data.csv) · AN74202 Analítica de Marketing y el Consumidor · UNITEC
**Fecha de congelamiento:** {metadatos['fecha_congelamiento']}
**Estado:** CONGELADO. Desde esta fecha no se cambian algoritmo, variables ni umbral.

## 1. Etiqueta
`churn = 1 − retained` (1 = el cliente se fuga). Tasa de fuga en la matriz de modelado: {tasa:.4f} ({int(y.sum()):,} de {len(y):,} clientes).

## 2. Variables de entrada
| Grupo | Variables | Transformación |
|---|---|---|
| Numéricas asimétricas | {', '.join(VARIABLES['numericas_log1p_z'])} | Imputación mediana + log1p + Z-Score |
| Numérica con 61 % de ceros | {', '.join(VARIABLES['numerica_rango_z'])} | Rango normal (QuantileTransformer) + Z-Score |
| Numérica simétrica | {', '.join(VARIABLES['numerica_z'])} | Z-Score |
| Nominales | {', '.join(VARIABLES['nominales_onehot'])} | One-hot con drop="first" (regla N − 1) |
| Binarias | {', '.join(VARIABLES['binarias'])} | Sin transformar |

**Variables excluidas:**
""" + "\n".join(f"- `{k}`: {v}" for k, v in EXCLUIDAS.items()) + f"""

## 3. Preprocesamiento
Todas las transformaciones viven dentro del Pipeline y se ajustan solo con el entrenamiento. Origen: {origen_prep}.
Constante del pipeline: `FECHA_REF = {FECHA_REF}` (antigüedad en días a esa fecha). Los días a la primera compra negativos se recortan a 0.

## 4. Algoritmo
`HistGradientBoostingClassifier(class_weight="balanced", random_state={SEMILLA})` con hiperparámetros {json.dumps(HIPERPARAMETROS)}, calibrado con `CalibratedClassifierCV(method="isotonic", cv=5)`.

## 5. Validación
StratifiedKFold de 5 pliegues, barajado, semilla {SEMILLA}, sobre {len(X_tr):,} clientes de entrenamiento. Conjunto de prueba (Tribunal Final): {len(X_te):,} clientes ({int(y_te.sum()):,} fugas). Fuente: {fuente_cv}.

| Métrica (validación cruzada) | Valor |
|---|---|
| AUC-ROC | {f(auc_cv)} ± {f(auc_de)} |
| Recall | {f(rec_cv)} ± {f(rec_de)} |
| PR-AUC | {f(pr_cv)} |

## 6. Rango esperado de la métrica primaria
**AUC-ROC esperado: {f(rango[0])} a {f(rango[1])}** (media ± 2 desviaciones de la validación cruzada).

| Métrica en prueba | Sin calibrar (umbral 0.50) | Calibrado (umbral operativo) |
|---|---|---|
| AUC-ROC | {f(auc_test)} | {f(auc_cal)} |
| PR-AUC | {f(prauc_test)} | {f(prauc_cal)} |
| Recall | {f(float(fila_050['recall']))} | {f(float(fila_op['recall']))} |
| Precisión | {f(float(fila_050['precision']))} | {f(float(fila_op['precision']))} |
| F1 | {f(float(fila_050['f1']))} | {f(float(fila_op['f1']))} |
| Exactitud (diagnóstico) | {f(float(fila_050['accuracy']))} | {f(float(fila_op['accuracy']))} |
| TN / FP / FN / TP | {int(fila_050['tn'])} / {int(fila_050['fp'])} / {int(fila_050['fn'])} / {int(fila_050['tp'])} | {int(fila_op['tn'])} / {int(fila_op['fp'])} / {int(fila_op['fn'])} / {int(fila_op['tp'])} |
| Recall en el 20 % superior · lift en el 10 % superior | {f(float(fila_op['recall_top20']))} · {f(float(fila_op['lift_top10']), 2)} | |

## 7. Umbral
**Umbral operativo congelado: {UMBRAL:.6f}** (percentil 80 de probabilidades calibradas fuera de muestra; objetivo: señalar al 20 % de la base). En prueba señala al {float(fila_op['pct_base_alertada']):.2f} % de los clientes ({int(fila_op['alertas_test']):,} alertas); la diferencia con el 20 % se debe a los empates que produce la calibración isotónica.

## 8. Calibración
| | Sin calibrar | Calibrado |
|---|---|---|
| Brier (prueba) | {f(float(fila_050['brier']))} | {f(float(fila_op['brier']))} |
| Probabilidad media | {f(float(fila_050['probabilidad_media']))} | {f(float(fila_op['probabilidad_media']))} |
| Tasa real de fuga | {f(float(fila_op['tasa_base_prueba']))} | {f(float(fila_op['tasa_base_prueba']))} |

## 9. Economía del error (supuestos editables, Directiva 14)
Costo de un Falso Negativo: {f(costo('nada', 'costo_unitario_fn'), 2)} · Costo de un Falso Positivo: {f(costo('nada', 'costo_unitario_fp'), 2)} · Razón: {f(costo('nada', 'razon_fn_fp'), 1)} : 1.

| Escenario en prueba | Costo total | Ahorro frente a no actuar |
|---|---|---|
| No hacer nada | {f(costo('nada', 'costo_total'), 2)} | — |
| Umbral 0.50 sin calibrar | {f(costo('0.50', 'costo_total'), 2)} | {f(costo('0.50', 'ahorro_vs_nada'), 2)} |
| Umbral operativo (capacidad 20 %) | {f(costo('operativo', 'costo_total'), 2)} | {f(costo('operativo', 'ahorro_vs_nada'), 2)} |

## 10. Riesgos y limitaciones
- La variable más influyente es la antigüedad (cohorte de registro): si el archivo ciego proviene de otra cohorte, vigilar deriva (PSI).
- Los costos del error dependen de supuestos (6 compras perdidas, 20 % de descuento en 2 compras) que deben validarse en el Avance 3.
- El umbral operativo responde a la capacidad (20 %), no al óptimo económico, que señalaría a la mayoría de la base.
- Las variables de correo se excluyeron por fuga de información; el modelo no debe reentrenarse con ellas.

## 11. Trazabilidad
| Elemento | Valor |
|---|---|
| SHA-256 del dato crudo (Training_data.csv) | `{metadatos['sha256_dato_crudo']}` |
| SHA-256 del pipeline (pipeline_campeon_v1.joblib) | `{huella}` |
| Python / scikit-learn / pandas / numpy | {metadatos['version_python']} / {metadatos['version_sklearn']} / {metadatos['version_pandas']} / {metadatos['version_numpy']} |
| Dependencias | requirements_congelado.txt |
| Reproducibilidad | {'APROBADA' if aprobado else 'RECHAZADA'} (diferencia máxima al recargar: {dif_recarga:.2e}; tolerancia {TOLERANCIA}) |
"""
RUTA_CARD.write_text(card, encoding="utf-8")
print("-" * 70)
print(f"Model card generado: {RUTA_CARD.relative_to(RAIZ)}")
print(f"Rango esperado AUC-ROC: {rango[0]:.4f} a {rango[1]:.4f} (fuente: {fuente_cv})")

# ---------------------------------------------------------------------------
# 6. COPIA A EVIDENCIAS
# ---------------------------------------------------------------------------
for ruta in (RUTA_MODELO, RUTA_HASH, RUTA_CARD, RUTA_REQ):
    if ruta.exists():
        shutil.copy2(ruta, RUTA_EVID / ruta.name)
        print(f"Copiado a evidencias/avance2/: {ruta.name}")
    else:
        print(f"[AVISO] No se encontró {ruta.name}; no se copió.")

print("=" * 70)
print("PIPELINE CONGELADO. No reentrenar ni cambiar el umbral en directivas posteriores.")
print("=" * 70)
