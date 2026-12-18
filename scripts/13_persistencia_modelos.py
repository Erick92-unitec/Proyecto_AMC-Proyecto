"""
Directiva 16 · Persistencia de auditoría de modelos en Firestore (Avance 2, AN74202).

Escribe en Firestore, en lotes de máximo 400 operaciones:
  1. auditoria_modelos/{nombre del modelo}: métricas de validación cruzada y de prueba.
  2. auditoria_modelos/campeon: hiperparámetros, umbral operativo, Brier, huella del pipeline y fecha.
  3. auditoria_transformacion/{variable}: transformación aplicada y auditoría antes/después.

Solo sube métricas agregadas: NO sube filas de clientes.
No reentrena el modelo ni cambia el umbral (ambos se leen del pipeline congelado de la Directiva 15).

Ejecución (desde la raíz del proyecto, con el entorno activo):
  python scripts/13_persistencia_modelos.py              -> escribe en Firestore
  python scripts/13_persistencia_modelos.py --simular    -> muestra lo que se enviaría, sin escribir
"""

import math
import re
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ---------------------------------------------------------------------------
# 0. RUTAS Y CONSTANTES
# ---------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

SIMULAR = "--simular" in sys.argv
MAX_OPS_LOTE = 400
SEMILLA = 42

RUTA_CRED = RAIZ / "credenciales" / "CREDENCIALES.json"
RUTA_MATRIZ = RAIZ / "datos" / "matriz_modelado.parquet"
RUTA_MODELO = RAIZ / "modelos" / "pipeline_campeon_v1.joblib"
RUTA_HASH = RAIZ / "modelos" / "pipeline_campeon_v1.sha256"
RUTA_TORNEO = RAIZ / "reportes" / "08_torneo_cv.csv"
RUTA_TRIB = RAIZ / "reportes" / "10_tribunal_metricas.csv"
RUTA_CAL = RAIZ / "reportes" / "11_calibracion.csv"
RUTA_COS = RAIZ / "reportes" / "11_costos.csv"

COL_MODELOS = "auditoria_modelos"
COL_TRANSF = "auditoria_transformacion"


# ---------------------------------------------------------------------------
# 1. UTILIDADES
# ---------------------------------------------------------------------------
def nativo(v):
    """Convierte tipos numpy/pandas a tipos nativos de Python aceptados por Firestore."""
    if isinstance(v, dict):
        return {str(k): nativo(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray, pd.Series)):
        return [nativo(x) for x in list(v)]
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.floating, float)):
        v = float(v)
        return None if math.isnan(v) or math.isinf(v) else v
    if isinstance(v, (pd.Timestamp, datetime)):
        return v.isoformat()
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return None
    return v


def clave(texto):
    """Nombre de campo seguro para Firestore: minúsculas, sin espacios ni símbolos."""
    t = str(texto).strip().lower()
    for a, b in zip("áéíóúñü", "aeiounu"):
        t = t.replace(a, b)
    t = re.sub(r"[^a-z0-9]+", "_", t).strip("_")
    return t or "campo"


def id_documento(nombre):
    """ID de documento = nombre del modelo (Firestore no admite '/' ni IDs '.' o '..')."""
    t = str(nombre).strip().replace("/", "-")
    return t if t not in ("", ".", "..") else "modelo_sin_nombre"


def normalizar(nombre):
    """Para emparejar el mismo modelo en distintos CSV."""
    return re.sub(r"[^a-z0-9]", "", clave(nombre))


def leer_csv(ruta, obligatorio=True):
    if not ruta.exists():
        if obligatorio:
            sys.exit(f"[ERROR] No existe {ruta.relative_to(RAIZ)}. Ejecute primero la directiva que lo genera.")
        return None
    return pd.read_csv(ruta, encoding="utf-8-sig")


def fila_a_dict(fila, excluir=()):
    """Convierte una fila de CSV en diccionario con claves seguras y valores nativos.
    Las celdas con formato '0.7324 ± 0.0039' se separan en media y desviación."""
    out = {}
    for c, v in fila.items():
        if c in excluir:
            continue
        k = clave(c)
        if isinstance(v, str) and "±" in v:
            a, b = v.split("±", 1)
            try:
                out[f"{k}_media"], out[f"{k}_de"] = float(a), float(b)
                continue
            except ValueError:
                pass
        out[k] = nativo(v)
    return out


def fila_que_contiene(df, texto):
    col = df.columns[0]
    m = df[df[col].astype(str).str.lower().str.contains(texto.lower(), regex=False)]
    return m.iloc[0] if len(m) else None


# ---------------------------------------------------------------------------
# 2. DOCUMENTOS DE MODELOS (auditoria_modelos/{nombre})
# ---------------------------------------------------------------------------
print("=" * 70)
print("DIRECTIVA 16 · PERSISTENCIA DE AUDITORÍA DE MODELOS" + ("  [MODO SIMULACIÓN]" if SIMULAR else ""))
print("=" * 70)

torneo = leer_csv(RUTA_TORNEO)
tribunal = leer_csv(RUTA_TRIB)
col_t, col_p = torneo.columns[0], tribunal.columns[0]

documentos = []  # lista de (colección, id, datos)
fecha = datetime.now().isoformat(timespec="seconds")

prueba_por_modelo = {normalizar(r[col_p]): r for _, r in tribunal.iterrows()}
usados = set()
for _, r in torneo.iterrows():
    nombre = str(r[col_t])
    n = normalizar(nombre)
    # Empareja por nombre exacto normalizado o por inclusión ("gradient boosted trees" ~ "gradient boosting")
    par = prueba_por_modelo.get(n)
    if par is None:
        par = next((v for k, v in prueba_por_modelo.items() if k[:8] == n[:8] and k not in usados), None)
    if par is not None:
        usados.add(normalizar(par[col_p]))
    documentos.append((COL_MODELOS, id_documento(nombre), {
        "modelo": nombre,
        "validacion_cruzada": fila_a_dict(r, excluir=(col_t,)),
        "prueba": fila_a_dict(par, excluir=(col_p,)) if par is not None else None,
        "fuente_validacion": f"reportes/{RUTA_TORNEO.name}",
        "fuente_prueba": f"reportes/{RUTA_TRIB.name}",
        "fecha_registro": fecha,
    }))
# Modelos que solo aparecen en el tribunal (por ejemplo, la línea base trivial)
for k, r in prueba_por_modelo.items():
    if k not in usados:
        documentos.append((COL_MODELOS, id_documento(r[col_p]), {
            "modelo": str(r[col_p]),
            "validacion_cruzada": None,
            "prueba": fila_a_dict(r, excluir=(col_p,)),
            "fuente_prueba": f"reportes/{RUTA_TRIB.name}",
            "fecha_registro": fecha,
        }))

# ---------------------------------------------------------------------------
# 3. DOCUMENTO DEL CAMPEÓN (auditoria_modelos/campeon)
# ---------------------------------------------------------------------------
if not RUTA_MODELO.exists():
    sys.exit("[ERROR] No existe modelos/pipeline_campeon_v1.joblib. Ejecute primero la Directiva 15.")
paquete = joblib.load(RUTA_MODELO)
meta = paquete.get("metadatos", {}) if isinstance(paquete, dict) else {}
modelo = paquete["modelo"] if isinstance(paquete, dict) else paquete
huella = RUTA_HASH.read_text(encoding="utf-8").split()[0] if RUTA_HASH.exists() else None

cal = leer_csv(RUTA_CAL)
f_op = fila_que_contiene(cal, "operativo")
f_050 = fila_que_contiene(cal, "sin calibrar")
costos = leer_csv(RUTA_COS, obligatorio=False)

campeon = {
    "version_modelo": meta.get("version_modelo", "pipeline_campeon_v1"),
    "algoritmo": meta.get("algoritmo", "HistGradientBoostingClassifier + CalibratedClassifierCV(isotonic)"),
    "hiperparametros": meta.get("hiperparametros"),
    "umbral_operativo": meta.get("umbral_operativo", f_op["umbral"] if f_op is not None else None),
    "brier_calibrado_prueba": f_op["brier"] if f_op is not None else None,
    "brier_sin_calibrar_prueba": f_050["brier"] if f_050 is not None else None,
    "metricas_umbral_operativo": fila_a_dict(f_op, excluir=(cal.columns[0],)) if f_op is not None else None,
    "huella_pipeline_sha256": huella,
    "huella_dato_crudo_sha256": meta.get("sha256_dato_crudo"),
    "variables_entrada": meta.get("variables_entrada"),
    "constantes": meta.get("constantes"),
    "semilla": meta.get("semilla", SEMILLA),
    "version_python": meta.get("version_python"),
    "version_sklearn": meta.get("version_sklearn"),
    "fecha_congelamiento": meta.get("fecha_congelamiento"),
    "fecha_registro": fecha,
}
if costos is not None:
    campeon["costos"] = {clave(r[costos.columns[0]]): fila_a_dict(r, excluir=(costos.columns[0],))
                         for _, r in costos.iterrows()}
documentos.append((COL_MODELOS, "campeon", campeon))

# ---------------------------------------------------------------------------
# 4. AUDITORÍA DE TRANSFORMACIÓN (auditoria_transformacion/{variable})
#    Estadísticos agregados de ENTRENAMIENTO antes y después del preprocesador.
#    Se ajusta un preprocesador solo para describir; el modelo congelado no se toca.
# ---------------------------------------------------------------------------
if RUTA_MATRIZ.exists():
    df = pd.read_parquet(RUTA_MATRIZ)
elif RUTA_MATRIZ.with_suffix(".csv").exists():
    df = pd.read_csv(RUTA_MATRIZ.with_suffix(".csv"), encoding="utf-8-sig")
else:
    sys.exit("[ERROR] No existe datos/matriz_modelado.parquet. Ejecute primero la Directiva 9.")

ENTRADAS = meta.get("variables_entrada") or [
    "avgordersize", "dias_a_1a_compra", "orderfrequency", "antiguedad_dias",
    "city", "favoriteday", "paperlesscommunication", "automaticrefill", "doorstepdelivery"]
X, y = df[ENTRADAS], df["churn"].astype(int)
X_tr, _, _, _ = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEMILLA)

try:
    from scripts.preprocesador import construir_preprocesador
    prep = construir_preprocesador()
except Exception:
    # Mismo preprocesador que está dentro del pipeline congelado
    prep = modelo.calibrated_classifiers_[0].estimator.named_steps["prep"]
    from sklearn.base import clone
    prep = clone(prep)
prep.fit(X_tr)

DESCRIPCION = {
    "avgordersize": "Imputación por mediana + log1p + Z-Score",
    "dias_a_1a_compra": "Imputación por mediana + log1p + Z-Score",
    "orderfrequency": "Transformación por rangos a normal (QuantileTransformer) + Z-Score",
    "antiguedad_dias": "Z-Score",
    "city": "One-hot con drop='first' (regla N − 1)",
    "favoriteday": "One-hot con drop='first' (regla N − 1)",
    "paperlesscommunication": "Sin transformar (binaria 0/1)",
    "automaticrefill": "Sin transformar (binaria 0/1)",
    "doorstepdelivery": "Sin transformar (binaria 0/1)",
}


def resumen(serie):
    s = pd.Series(np.asarray(serie, dtype=float).ravel())
    r = lambda v: round(float(v), 6)
    return {"media": r(s.mean()), "desviacion": r(s.std()), "asimetria": r(s.skew()),
            "minimo": r(s.min()), "maximo": r(s.max()), "nulos": int(s.isna().sum()),
            "pct_ceros": r((s == 0).mean() * 100)}


for nombre_t, trans, cols in prep.transformers_:
    if nombre_t == "remainder" or trans == "drop":
        continue
    cols = list(cols)
    salida = X_tr[cols].to_numpy() if trans == "passthrough" else trans.transform(X_tr[cols])
    if hasattr(salida, "toarray"):
        salida = salida.toarray()
    salida = np.asarray(salida, dtype=float)
    es_ohe = hasattr(trans, "categories_")
    pos = 0
    for i, var in enumerate(cols):
        doc = {"variable": var, "transformacion": DESCRIPCION.get(var, str(trans)),
               "paso_preprocesador": nombre_t, "conjunto": "entrenamiento",
               "filas_auditadas": len(X_tr), "fecha_registro": fecha}
        if es_ohe:
            cats = [str(c) for c in trans.categories_[i]]
            drop = getattr(trans, "drop_idx_", None)
            ref = cats[int(drop[i])] if drop is not None and drop[i] is not None else None
            n_cols = len(cats) - (1 if ref is not None else 0)
            frec = X_tr[var].astype(str).value_counts(normalize=True).mul(100).round(2)
            doc["antes"] = {"tipo": "nominal", "categorias": cats, "n_categorias": len(cats),
                            "frecuencia_pct": {clave(k): v for k, v in frec.items()},
                            "nulos": int(X_tr[var].isna().sum())}
            doc["despues"] = {"columnas_dummy": n_cols, "categoria_referencia": ref,
                              "proporcion_por_columna": {clave(c): round(float(salida[:, pos + j].mean()), 6)
                                                         for j, c in enumerate([c for c in cats if c != ref])}}
            pos += n_cols
        else:
            doc["antes"] = resumen(X_tr[var])
            doc["despues"] = resumen(salida[:, pos])
            pos += 1
        documentos.append((COL_TRANSF, id_documento(var), doc))

# ---------------------------------------------------------------------------
# 5. CONTROL: ningún documento contiene filas de clientes
# ---------------------------------------------------------------------------
documentos = [(c, i, nativo(d)) for c, i, d in documentos]
if any(len(str(d)) > 50_000 for _, _, d in documentos):
    sys.exit("[ERROR] Un documento parece contener datos individuales de clientes. No se envió nada.")
print(f"Control de privacidad: {len(documentos)} documentos con métricas agregadas; 0 filas de clientes.")

# ---------------------------------------------------------------------------
# 6. ENVÍO A FIRESTORE EN LOTES DE MÁXIMO 400 OPERACIONES
# ---------------------------------------------------------------------------
print("-" * 70)
if SIMULAR:
    for c, i, d in documentos:
        print(f"[simulado] {c}/{i}  ({len(d)} campos)")
    n_lotes = math.ceil(len(documentos) / MAX_OPS_LOTE)
    print("-" * 70)
    print(f"SIMULACIÓN: {len(documentos)} documentos en {n_lotes} lote(s). No se escribió nada en Firestore.")
    sys.exit(0)

if not RUTA_CRED.exists():
    sys.exit("[ERROR] No se encontró credenciales/CREDENCIALES.json.")

import firebase_admin
from firebase_admin import credentials, firestore

# La credencial se usa solo para autenticar; su contenido nunca se imprime.
if not firebase_admin._apps:
    firebase_admin.initialize_app(credentials.Certificate(str(RUTA_CRED)))
db = firestore.client()

lote, ops, n_lotes, enviados = db.batch(), 0, 0, 0
for c, i, d in documentos:
    lote.set(db.collection(c).document(i), d)
    ops += 1
    print(f"  + {c}/{i}")
    if ops == MAX_OPS_LOTE:
        lote.commit()
        n_lotes += 1
        enviados += ops
        print(f"Lote {n_lotes} enviado: {ops} operaciones")
        lote, ops = db.batch(), 0
if ops:
    lote.commit()
    n_lotes += 1
    enviados += ops
    print(f"Lote {n_lotes} enviado: {ops} operaciones")

print("-" * 70)
por_col = pd.Series([c for c, _, _ in documentos]).value_counts()
for c, n in por_col.items():
    print(f"{c}: {n} documentos")
print(f"TOTAL: {enviados} documentos enviados en {n_lotes} lote(s) (máximo {MAX_OPS_LOTE} operaciones por lote).")
print("=" * 70)
