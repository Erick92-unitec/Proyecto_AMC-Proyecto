"""
Retroalimentación del Avance 1 · Directriz 3 · Persistencia en Cloud Firestore de los resultados nuevos.

Complementa a scripts/13_persistencia_modelos.py (no lo reemplaza). Escribe, en lotes de máximo 400:
  - auditoria_modelos/valoracion_financiera          (script 15: ingreso en riesgo, matriz valorada, retorno)
  - auditoria_transformacion/protocolo_cronologico   (script 16: protocolo, cohortes, sensibilidad)

Solo métricas agregadas: no sube filas de clientes. No reentrena ni cambia el umbral.

Ejecución:
  python scripts/17_persistencia_retroalimentacion.py --simular   (muestra lo que enviaría)
  python scripts/17_persistencia_retroalimentacion.py             (escribe en Firestore)
"""

import math
import re
import sys
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

RAIZ = Path(__file__).resolve().parent.parent
REP = RAIZ / "reportes"
RUTA_CRED = RAIZ / "credenciales" / "CREDENCIALES.json"
SIMULAR = "--simular" in sys.argv
MAX_OPS_LOTE = 400


def nativo(v):
    if isinstance(v, dict):
        return {str(k): nativo(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [nativo(x) for x in v]
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if math.isnan(float(v)) or math.isinf(float(v)) else float(v)
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return None
    return v


def clave(t):
    t = unicodedata.normalize("NFKD", str(t)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", t).strip("_")


def leer(nombre):
    ruta = REP / nombre
    if not ruta.exists():
        sys.exit(f"[ERROR] Falta reportes/{nombre}. Ejecute primero el script que lo genera.")
    return pd.read_csv(ruta, encoding="utf-8-sig")


fecha = datetime.now().isoformat(timespec="seconds")
ingreso = leer("15_ingreso_en_riesgo.csv")
valorada = leer("15_matriz_valorada.csv")
retorno = leer("15_retorno_campana.csv")
protocolo = leer("16_protocolo_cronologico.csv")
cohortes = leer("16_cohortes_migrados.csv")
sens = leer("16_sensibilidad_cronologica.csv")

documentos = [
    ("auditoria_modelos", "valoracion_financiera", {
        "descripcion": "Ingreso en riesgo y matriz de confusión valorada (retroalimentación Avance 1, directriz 1)",
        "ingreso_en_riesgo": {clave(r["concepto"]): {"valor": r["valor"], "unidad": r["unidad"]}
                              for _, r in ingreso.iterrows()},
        "matriz_valorada": valorada.to_dict(orient="records"),
        "retorno_campana": retorno.to_dict(orient="records"),
        "fuente": "scripts/15_valoracion_financiera.py",
        "fecha_registro": fecha,
    }),
    ("auditoria_transformacion", "protocolo_cronologico", {
        "descripcion": "Protocolo de registros con firstorder < created (retroalimentación Avance 1, directriz 2)",
        "reglas": ["R1: ind_migrado = 1 si firstorder < created",
                   "R2: antiguedad_neta = FECHA_REF - min(created, firstorder)",
                   "R3: dias_a_1a_compra recortado a 0",
                   "R4: sensibilidad; se mantiene v1 si ninguna variante mejora más de 1 DE"],
        "resumen": {clave(r["control"]): r["valor"] for _, r in protocolo.iterrows()},
        "cohortes": cohortes.to_dict(orient="records"),
        "sensibilidad": sens.to_dict(orient="records"),
        "fuente": "scripts/16_protocolo_cronologico.py",
        "fecha_registro": fecha,
    }),
]
documentos = [(c, i, nativo(d)) for c, i, d in documentos]

print("=" * 70)
print("PERSISTENCIA DE LA RETROALIMENTACIÓN EN FIRESTORE" + ("  [MODO SIMULACIÓN]" if SIMULAR else ""))
print("=" * 70)
if SIMULAR:
    for c, i, d in documentos:
        print(f"[simulado] {c}/{i}  ({len(d)} campos)")
    print(f"SIMULACIÓN: {len(documentos)} documentos en 1 lote. No se escribió nada.")
    sys.exit(0)

if not RUTA_CRED.exists():
    sys.exit("[ERROR] No se encontró credenciales/CREDENCIALES.json.")
import firebase_admin
from firebase_admin import credentials, firestore

if not firebase_admin._apps:
    firebase_admin.initialize_app(credentials.Certificate(str(RUTA_CRED)))  # contenido nunca impreso
db = firestore.client()

lote, ops, n_lotes = db.batch(), 0, 0
for c, i, d in documentos:
    lote.set(db.collection(c).document(i), d)
    ops += 1
    print(f"  + {c}/{i}")
    if ops == MAX_OPS_LOTE:
        lote.commit(); n_lotes += 1; lote, ops = db.batch(), 0
if ops:
    lote.commit(); n_lotes += 1
print(f"TOTAL: {len(documentos)} documentos enviados en {n_lotes} lote(s).")
