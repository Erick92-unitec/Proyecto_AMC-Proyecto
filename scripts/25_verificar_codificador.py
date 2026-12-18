"""Fase VI/Verificación · Auditoría del OneHotEncoder del modelo congelado ante categorías desconocidas."""

from pathlib import Path
import sys

import pandas as pd

# Configurar salida UTF-8 en consola Windows
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# Asegurar importación de módulos en scripts/
RUTA_SCRIPTS = Path(__file__).resolve().parent
RAIZ_PROYECTO = RUTA_SCRIPTS.parent
if str(RUTA_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(RUTA_SCRIPTS))

from carga_modelo import cargar_modelo_congelado, _localizar_one_hot_encoders

RUTA_MATRIZ = RAIZ_PROYECTO / "datos" / "matriz_modelado.parquet"
RUTA_REPORTE = RAIZ_PROYECTO / "reportes" / "25_verificacion_codificador.csv"
TOLERANCIA = 0.000001

print("=" * 80)
print("VERIFICACIÓN DEL CODIFICADOR CATEGÓRICO (modelo congelado en memoria)")
print("=" * 80)

# 1. Cargar modelo congelado mediante cargar_modelo_congelado() (verifica SHA-256)
modelo, categorias = cargar_modelo_congelado()
metadatos = getattr(modelo, "metadatos_", {})
variables_entrada = metadatos.get(
    "variables_entrada",
    [
        "avgordersize",
        "dias_a_1a_compra",
        "orderfrequency",
        "antiguedad_dias",
        "city",
        "favoriteday",
        "paperlesscommunication",
        "automaticrefill",
        "doorstepdelivery",
    ],
)

print(f"SHA-256 verificado: {metadatos.get('sha256_verificado', 'n/d')}")
print(f"Ajustes de handle_unknown en memoria: {metadatos.get('ajustes_handle_unknown_en_memoria', 0)}")

# 2. Inspeccionar drop, handle_unknown y categorías por variable en los calibradores
calibradores = getattr(modelo, "calibrated_classifiers_", [])
ohe_ref = _localizar_one_hot_encoders(calibradores[0])[0]
drop_cfg = ohe_ref.get_params().get("drop")
handle_cfg = ohe_ref.get_params().get("handle_unknown")

print(f"\nParámetros del OneHotEncoder (n_calibradores={len(calibradores)}):")
print(f"  - drop:           {drop_cfg}")
print(f"  - handle_unknown: {handle_cfg}")
print("  - Categorías conocidas por variable:")
for var_cat, lista_cats in categorias.items():
    print(f"      * {var_cat} ({len(lista_cats)}): {lista_cats}")

# Confirmar uniformidad en todos los calibradores
for idx, cal in enumerate(calibradores):
    ohe_i = _localizar_one_hot_encoders(cal)[0]
    assert ohe_i.get_params().get("handle_unknown") == "ignore", (
        f"Calibrador {idx} no tiene handle_unknown='ignore'"
    )

# 3. Construir dos filas sintéticas copiadas de un cliente real de matriz_modelado.parquet
df_matriz = pd.read_parquet(RUTA_MATRIZ)
cliente_real = df_matriz[variables_entrada].iloc[[0]].copy()

fila_conocida = cliente_real.copy()
fila_conocida["city"] = "CBA"
fila_conocida["favoriteday"] = "Friday"

fila_desconocida = cliente_real.copy()
fila_desconocida["city"] = "ZZZ"
fila_desconocida["favoriteday"] = "Feriado"

lote_sintetico = pd.concat([fila_conocida, fila_desconocida], ignore_index=True)

# 4. Predecir sin excepciones y comparar probabilidades
probs = modelo.predict_proba(lote_sintetico)[:, 1]
prob_cba_friday = float(probs[0])
prob_zzz_feriado = float(probs[1])
diferencia = abs(prob_zzz_feriado - prob_cba_friday)
cumple = diferencia < TOLERANCIA

print("\nPrueba con dos filas sintéticas copiadas del cliente real (índice 0):")
print(f"  - Fila 1 (city='CBA', favoriteday='Friday'):   prob = {prob_cba_friday:.10f}")
print(f"  - Fila 2 (city='ZZZ', favoriteday='Feriado'):  prob = {prob_zzz_feriado:.10f}")
print(f"  - Diferencia absoluta:                         {diferencia:.10e}")
print(f"  - Tolerancia (< {TOLERANCIA:.6f}):                 {'APROBADA' if cumple else 'RECHAZADA'}")

assert cumple, (
    f"La diferencia ({diferencia}) excede la tolerancia ({TOLERANCIA})."
)

# 5. Exportar reporte CSV UTF-8 con BOM
filas_reporte = []
for var_cat, lista_cats in categorias.items():
    filas_reporte.append(
        {
            "variable": var_cat,
            "drop": str(drop_cfg),
            "handle_unknown": str(handle_cfg),
            "n_categorias": len(lista_cats),
            "categorias": " | ".join(lista_cats),
            "n_calibradores": len(calibradores),
            "ajustes_en_memoria": metadatos.get("ajustes_handle_unknown_en_memoria", 0),
            "prob_cba_friday": round(prob_cba_friday, 10),
            "prob_zzz_feriado": round(prob_zzz_feriado, 10),
            "diferencia_abs": diferencia,
            "tolerancia": TOLERANCIA,
            "cumple_tolerancia": cumple,
        }
    )

RUTA_REPORTE.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(filas_reporte).to_csv(RUTA_REPORTE, index=False, encoding="utf-8-sig")
print(f"\nReporte exportado: {RUTA_REPORTE}")
print("=" * 80)
