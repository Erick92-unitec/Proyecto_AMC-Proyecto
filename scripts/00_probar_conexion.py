"""Script de diagnóstico de conexión con Firebase Admin y Cloud Firestore."""

from pathlib import Path
import sys
import firebase_admin
from firebase_admin import credentials, firestore

# -------------------------------------------------------------------------
# Compuerta 1: Localizar credenciales/CREDENCIALES.json sin imprimir contenido
# -------------------------------------------------------------------------
raiz_proyecto = Path(__file__).resolve().parent.parent
ruta_credenciales = raiz_proyecto / "credenciales" / "CREDENCIALES.json"

if not ruta_credenciales.is_file():
    print(f"ERROR: No se encontró el archivo de credenciales en {ruta_credenciales}")
    sys.exit(1)

print("[APROBADA] Compuerta 1: Archivo de credenciales localizado correctamente.")

# -------------------------------------------------------------------------
# Compuerta 2: Inicializar firebase_admin con Firestore e imprimir ID proyecto
# -------------------------------------------------------------------------
cred = credentials.Certificate(str(ruta_credenciales))
if not firebase_admin._apps:
    app = firebase_admin.initialize_app(cred)
else:
    app = firebase_admin.get_app()

db = firestore.client(app=app)
proyecto_id = app.project_id or db.project

if not proyecto_id:
    print("ERROR: No se pudo determinar el ID del proyecto de Firebase.")
    sys.exit(1)

print(f"ID del proyecto: {proyecto_id}")
print("[APROBADA] Compuerta 2: Firebase Admin y Firestore inicializados.")

# -------------------------------------------------------------------------
# Compuerta 3: Escribir documento de prueba en la colección diagnostico_conexion
# -------------------------------------------------------------------------
datos_esperados = {
    "estado": "CONEXION_CERTIFICADA",
    "asignatura": "AN74202",
    "dataset": "Training_data.csv",
    "periodo": "Q4 2026",
}

doc_ref = db.collection("diagnostico_conexion").document("prueba")
doc_ref.set(datos_esperados)
print("[APROBADA] Compuerta 3: Documento 'prueba' escrito en 'diagnostico_conexion'.")

# -------------------------------------------------------------------------
# Compuerta 4: Leer el documento de vuelta y verificar coincidencia exacta
# -------------------------------------------------------------------------
snapshot = doc_ref.get()
if not snapshot.exists:
    print("ERROR: El documento 'diagnostico_conexion/prueba' no existe tras la escritura.")
    sys.exit(1)

datos_leidos = snapshot.to_dict()
if datos_leidos != datos_esperados:
    print("ERROR: Los datos leídos desde Firestore no coinciden con los escritos.")
    sys.exit(1)

print("[APROBADA] Compuerta 4: Lectura y verificación de coincidencia exitosas.")

# -------------------------------------------------------------------------
# Veredicto final
# -------------------------------------------------------------------------
print("VEREDICTO FINAL: CERTIFICADO")
