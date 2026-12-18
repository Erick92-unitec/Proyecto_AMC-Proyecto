"""Directiva 23 · Persistencia del Avance 3 en Cloud Firestore (lotes <= 400, modo idempotente)."""

from datetime import datetime
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# =============================================================================
# 0. Rutas y constantes
# =============================================================================
RAIZ = Path(__file__).resolve().parent.parent
RUTA_SCRIPTS = Path(__file__).resolve().parent
if str(RUTA_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(RUTA_SCRIPTS))

from preprocesador import VARS_BINARIAS, VARS_NOMINALES, VARS_NUMERICAS

SIMULAR = "--simular" in sys.argv
MAX_OPS_LOTE = 400
LIMITE_OPS_TOTALES = 15000
TAM_BLOQUE = 250
VERSION_MODELO = "pipeline_campeon_v1"

RUTA_CRED = RAIZ / "credenciales" / "CREDENCIALES.json"
RUTA_CARTERA = RAIZ / "datos" / "cartera_valorada.parquet"
RUTA_REP = RAIZ / "reportes"

VARS_ENTRADA = list(VARS_NUMERICAS) + list(VARS_NOMINALES) + list(VARS_BINARIAS)


def nativo(v):
    """Convierte tipos numpy/pandas a tipos nativos de Python; NaN/Inf -> None."""
    if isinstance(v, dict):
        return {str(k): nativo(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray, pd.Series)):
        return [nativo(x) for x in list(v)]
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.floating, float)):
        val = float(v)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(v, (pd.Timestamp, datetime)):
        return v.isoformat()
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return None
    if isinstance(v, str):
        return v
    return str(v)


def leer_csv(nombre: str) -> pd.DataFrame:
    ruta = RUTA_REP / nombre
    if not ruta.exists():
        sys.exit(f"[ERROR] No existe reportes/{nombre}.")
    return pd.read_csv(ruta, encoding="utf-8-sig")


def df_a_registros(df: pd.DataFrame) -> list[dict]:
    return [nativo(row) for row in df.to_dict(orient="records")]


# =============================================================================
# 1. Carga y validación de insumos
# =============================================================================
print("=" * 80)
print("DIRECTIVA 23 · PERSISTENCIA DEL AVANCE 3 EN FIRESTORE" + (" [SIMULACIÓN]" if SIMULAR else ""))
print("=" * 80)

if not RUTA_CARTERA.exists():
    sys.exit("[ERROR] No existe datos/cartera_valorada.parquet.")

df_cartera = pd.read_parquet(RUTA_CARTERA)
df_presc = leer_csv("21_prescripcion_por_cliente.csv")

df_clientes = df_cartera[["custid", "prob", *VARS_ENTRADA]].merge(
    df_presc[["custid", "segmento", "tactica", "ingreso_mensual", "ltv_proyectado"]],
    on="custid",
    how="inner",
)
if len(df_clientes) != len(df_cartera):
    sys.exit(
        f"[ERROR] Desajuste al unir cartera ({len(df_cartera)}) y prescripción ({len(df_clientes)})."
    )

fecha_actual = datetime.now().isoformat(timespec="seconds")
documentos: list[tuple[str, str, dict]] = []

# =============================================================================
# 2. Colección 1: clientes_historicos (bloque_000 .. bloque_119)
#    Colección 2: puntajes (historico_000 .. historico_119)
# =============================================================================
cols_cliente = ["custid", *VARS_ENTRADA, "segmento", "tactica", "ingreso_mensual", "ltv_proyectado"]
n_clientes = len(df_clientes)
n_bloques = math.ceil(n_clientes / TAM_BLOQUE)

for idx in range(n_bloques):
    inicio = idx * TAM_BLOQUE
    fin = min(inicio + TAM_BLOQUE, n_clientes)
    sub = df_clientes.iloc[inicio:fin]

    registros_clientes = df_a_registros(sub[cols_cliente])
    documentos.append(
        (
            "clientes_historicos",
            f"bloque_{idx:03d}",
            {
                "clientes": registros_clientes,
                "fecha_carga": fecha_actual,
                "version_modelo": VERSION_MODELO,
            },
        )
    )

    registros_puntajes = df_a_registros(sub[["custid", "prob"]])
    documentos.append(
        (
            "puntajes",
            f"historico_{idx:03d}",
            {
                "puntajes": registros_puntajes,
                "origen": "historico",
                "fecha_carga": fecha_actual,
                "version_modelo": VERSION_MODELO,
            },
        )
    )

# =============================================================================
# 3. Colección 3: alertas_retencion (táctica Retener o Reactivar, ID = custid)
# =============================================================================
df_alertas = df_presc[df_presc["tactica"].isin(["Retener", "Reactivar"])].copy()
cols_alerta = [
    "prob",
    "segmento",
    "tactica",
    "accion",
    "canal",
    "responsable",
    "costo",
    "valor_neto",
    "prioridad",
]

for _, fila in df_alertas.iterrows():
    doc_id = str(fila["custid"]).strip()
    if not doc_id or "/" in doc_id or doc_id in (".", ".."):
        sys.exit(f"[ERROR] custid inválido para ID de documento: {doc_id!r}")
    payload = nativo({c: fila[c] for c in cols_alerta})
    payload["custid"] = doc_id
    payload["origen"] = "historico"
    payload["fecha"] = fecha_actual
    documentos.append(("alertas_retencion", doc_id, payload))

# =============================================================================
# 4. Colección 4: auditoria_modelos (4 documentos de Avance 3)
# =============================================================================
df_imp = leer_csv("18_importancia.csv").sort_values("puesto", ascending=True).head(5)
df_hip = leer_csv("18_hipotesis.csv")
df_fuga = leer_csv("18_auditoria_fuga.csv")

documentos.append(
    (
        "auditoria_modelos",
        "avance3_explicabilidad",
        {
            "top5_importancia": df_a_registros(df_imp),
            "veredicto_hipotesis": df_a_registros(df_hip),
            "auditoria_fuga": df_a_registros(df_fuga),
            "fecha_registro": fecha_actual,
        },
    )
)

df_tab2 = leer_csv("19_monetizacion_resumen.csv")
df_tab3 = leer_csv("20_roi_estrategias.csv")
df_sens = leer_csv("20_sensibilidad.csv")
df_sup = leer_csv("supuestos_avance3.csv")

df_eq = df_tab3[["estrategia", "equilibrio_eficacia_fijo", "equilibrio_eficacia_proporcional"]]

documentos.append(
    (
        "auditoria_modelos",
        "avance3_economia",
        {
            "indicadores_tabla2": df_a_registros(df_tab2),
            "estrategias_tabla3": df_a_registros(df_tab3),
            "equilibrio": df_a_registros(df_eq),
            "sensibilidad": df_a_registros(df_sens),
            "supuestos": df_a_registros(df_sup),
            "fecha_registro": fecha_actual,
        },
    )
)

df_seg = leer_csv("21_resumen_segmentos.csv")
df_tac = leer_csv("21_resumen_tacticas.csv")

documentos.append(
    (
        "auditoria_modelos",
        "avance3_prescripcion",
        {
            "resumen_segmentos": df_a_registros(df_seg),
            "resumen_tacticas": df_a_registros(df_tac),
            "fecha_registro": fecha_actual,
        },
    )
)

df_umbral_eval = leer_csv("27_evaluacion_umbrales_prueba.csv")
df_rejilla_svm = leer_csv("26_rejilla_svm.csv")
fila_econ = df_umbral_eval[
    df_umbral_eval["escenario"].astype(str).str.contains("Umbral económico operable", regex=False)
]
umbral_econ = nativo(fila_econ.iloc[0]["umbral"]) if len(fila_econ) else 0.16

documentos.append(
    (
        "auditoria_modelos",
        "avance3_umbral_economico",
        {
            "regla": "Máximo umbral en OOF de entrenamiento con Recall OOF >= 0.80",
            "umbral_economico": umbral_econ,
            "evaluacion_prueba_tabla_a2": df_a_registros(df_umbral_eval),
            "rejilla_svm": df_a_registros(df_rejilla_svm),
            "fecha_registro": fecha_actual,
        },
    )
)

# =============================================================================
# 5. Conteo previo de operaciones y control de límite (15,000)
# =============================================================================
conteo_por_coleccion: dict[str, int] = {}
for col, _, _ in documentos:
    conteo_por_coleccion[col] = conteo_por_coleccion.get(col, 0) + 1

total_ops = len(documentos)
lotes_previstos = math.ceil(total_ops / MAX_OPS_LOTE)

print("\nOperaciones previstas antes de escribir:")
for col, cnt in conteo_por_coleccion.items():
    print(f"  - {col}: {cnt:,} documentos")
print(f"  TOTAL PREVISTO: {total_ops:,} operaciones en {lotes_previstos} lote(s) (máx. {MAX_OPS_LOTE}/lote)")

if total_ops > LIMITE_OPS_TOTALES:
    sys.exit(
        f"[ABORTADO] Operaciones previstas ({total_ops:,}) superan el límite de {LIMITE_OPS_TOTALES:,}."
    )

if SIMULAR:
    print("\n[SIMULACIÓN] No se escribió en Firestore.")
    sys.exit(0)

# =============================================================================
# 6. Escritura idempotente en Firestore (lotes <= 400 con set)
# =============================================================================
if not RUTA_CRED.exists():
    sys.exit("[ERROR] No se encontró credenciales/CREDENCIALES.json.")

import firebase_admin
from firebase_admin import credentials, firestore

if not firebase_admin._apps:
    firebase_admin.initialize_app(credentials.Certificate(str(RUTA_CRED)))  # contenido nunca impreso
db = firestore.client()

escritos_por_coleccion: dict[str, int] = {}
lote = db.batch()
ops_lote = 0
lotes_enviados = 0

for col, doc_id, data in documentos:
    lote.set(db.collection(col).document(doc_id), data)
    ops_lote += 1
    escritos_por_coleccion[col] = escritos_por_coleccion.get(col, 0) + 1

    if ops_lote == MAX_OPS_LOTE:
        lote.commit()
        lotes_enviados += 1
        print(f"  Lote {lotes_enviados}/{lotes_previstos} confirmado ({ops_lote} operaciones).", flush=True)
        lote = db.batch()
        ops_lote = 0

if ops_lote > 0:
    lote.commit()
    lotes_enviados += 1
    print(f"  Lote {lotes_enviados}/{lotes_previstos} confirmado ({ops_lote} operaciones).", flush=True)

print("\nResumen final de persistencia en Firestore:")
for col, cnt in escritos_por_coleccion.items():
    print(f"  - {col}: {cnt:,} documentos escritos")
print(f"  Total de documentos escritos: {sum(escritos_por_coleccion.values()):,}")
print(f"  Lotes enviados: {lotes_enviados}")
print("=" * 80)
