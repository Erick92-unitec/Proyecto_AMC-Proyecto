"""Persistencia en Cloud Firestore del diccionario de datos y supuestos estadísticos (AN74202)."""

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import firebase_admin
from firebase_admin import credentials, firestore

# =========================================================================
# 1. Rutas y validación de credenciales (sin imprimir su contenido)
# =========================================================================
raiz_proyecto = Path(__file__).resolve().parent.parent
ruta_credenciales = raiz_proyecto / "credenciales" / "CREDENCIALES.json"
ruta_datos = raiz_proyecto / "ARCHIVO" / "Training_data.csv"
ruta_reportes = raiz_proyecto / "reportes"

if not ruta_credenciales.is_file():
    print(f"ERROR: No se encontró el archivo de credenciales en {ruta_credenciales}")
    sys.exit(1)

MAX_OPS_LOTE = 400


def convertir_dict_nativo(registro):
    """Convierte valores NumPy/Pandas de un diccionario a tipos nativos de Python."""
    limpio = {}
    for clave, valor in registro.items():
        if pd.isna(valor):
            limpio[str(clave)] = None
        elif isinstance(valor, (np.bool_, bool)):
            limpio[str(clave)] = bool(valor)
        elif isinstance(valor, (np.integer, int)):
            limpio[str(clave)] = int(valor)
        elif isinstance(valor, (np.floating, float)):
            limpio[str(clave)] = float(valor)
        else:
            limpio[str(clave)] = str(valor)
    return limpio


# =========================================================================
# 2. Inicialización de Firebase Admin y cliente de Firestore
# =========================================================================
cred = credentials.Certificate(str(ruta_credenciales))
if not firebase_admin._apps:
    app = firebase_admin.initialize_app(cred)
else:
    app = firebase_admin.get_app()

db = firestore.client(app=app)
proyecto_id = app.project_id or db.project

print("=" * 84)
print("PERSISTENCIA DE AUDITORÍA EN CLOUD FIRESTORE (AN74202)")
print("=" * 84)
print(f"ID del proyecto: {proyecto_id}")

# =========================================================================
# 3. Preparación de documentos sin incluir filas individuales de clientes
# =========================================================================
operaciones_escritura = []

# 3.1 Colección auditoria_diccionario y documentos simples de auditoria_supuestos
tablas_simples = [
    ("01_diccionario_datos.csv", "auditoria_diccionario", "", "nombre", None),
    ("02_normalidad.csv", "auditoria_supuestos", "normalidad_", "variable", "normalidad"),
    ("03_outliers_tukey.csv", "auditoria_supuestos", "tukey_", "variable", "outliers_tukey"),
    ("04_vif.csv", "auditoria_supuestos", "vif_", "variable", "multicolinealidad_vif"),
]

for archivo_csv, coleccion, prefijo_id, col_id, tipo_supuesto in tablas_simples:
    df_tabla = pd.read_csv(ruta_reportes / archivo_csv, encoding="utf-8-sig")
    for _, fila in df_tabla.iterrows():
        doc_id = f"{prefijo_id}{fila[col_id]}"
        payload = convertir_dict_nativo(fila.to_dict())
        if tipo_supuesto is not None:
            payload["tipo_supuesto"] = tipo_supuesto
        operaciones_escritura.append((db.collection(coleccion).document(doc_id), payload))

# 3.2 Colección auditoria_supuestos -> levene_<variable> (agrupaciones retained y city)
df_homo = pd.read_csv(ruta_reportes / "04_homocedasticidad.csv", encoding="utf-8-sig")
for var, grupo_var in df_homo.groupby("variable", sort=False):
    var_str = str(var)
    datos_levene = {
        "tipo_supuesto": "homocedasticidad",
        "variable": var_str,
        "agrupaciones": {},
    }
    for _, fila in grupo_var.iterrows():
        agrup = str(fila["agrupacion"])
        detalle = {
            k: v for k, v in fila.to_dict().items() if k not in ("agrupacion", "variable")
        }
        datos_levene["agrupaciones"][agrup] = convertir_dict_nativo(detalle)

    ref_levene = db.collection("auditoria_supuestos").document(f"levene_{var_str}")
    operaciones_escritura.append((ref_levene, datos_levene))

# 3.3 Colección auditoria_supuestos -> durbin_watson
df_indep = pd.read_csv(ruta_reportes / "04_independencia.csv", encoding="utf-8-sig")
datos_dw = {
    "tipo_supuesto": "independencia_durbin_watson",
    "ordenes": [convertir_dict_nativo(fila.to_dict()) for _, fila in df_indep.iterrows()],
}
ref_dw = db.collection("auditoria_supuestos").document("durbin_watson")
operaciones_escritura.append((ref_dw, datos_dw))

# 3.4 Documento auditoria_dataset/training_data (metadatos agregados + SHA-256)
df_crudo = pd.read_csv(ruta_datos, encoding="utf-8-sig", dtype={"custid": str})
n_filas_ds, n_cols_ds = df_crudo.shape

with open(ruta_datos, "rb") as archivo_bin:
    hash_sha256 = hashlib.file_digest(archivo_bin, "sha256").hexdigest()

fecha_ejecucion = datetime.now(timezone.utc).isoformat()
datos_dataset = {
    "archivo": "ARCHIVO/Training_data.csv",
    "asignatura": "AN74202",
    "filas": int(n_filas_ds),
    "columnas": int(n_cols_ds),
    "hash_sha256": str(hash_sha256),
    "fecha_ejecucion": str(fecha_ejecucion),
}
ref_dataset = db.collection("auditoria_dataset").document("training_data")
operaciones_escritura.append((ref_dataset, datos_dataset))

# =========================================================================
# 4. Envío por lotes (batch) de máximo 400 operaciones
# =========================================================================
documentos_escritos = 0
lotes_enviados = 0

for inicio in range(0, len(operaciones_escritura), MAX_OPS_LOTE):
    sublote = operaciones_escritura[inicio : inicio + MAX_OPS_LOTE]
    batch = db.batch()
    for ref_doc, payload in sublote:
        batch.set(ref_doc, payload)
    batch.commit()
    documentos_escritos += len(sublote)
    lotes_enviados += 1

print(f"Documentos escritos: {documentos_escritos}")
print(f"Lotes enviados (máx {MAX_OPS_LOTE} ops/lote): {lotes_enviados}")
print(f"Hash SHA-256 de Training_data.csv: {hash_sha256}")
print("Estado: PERSISTENCIA COMPLETADA EXITOSAMENTE")
print("=" * 84)
