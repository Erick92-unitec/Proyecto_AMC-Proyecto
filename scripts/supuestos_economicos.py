"""Parámetros económicos y operativos centralizados para el Avance 3 (Fases VI, VII y VIII)."""

from pathlib import Path
import pandas as pd

# =============================================================================
# Constantes operativas, financieras y del modelo congelado (una por línea)
# =============================================================================
DIAS_MES = 365 / 12  # Conversión estándar de año calendario (365 días / 12 meses) para anualizar tasas y recencia
COMPRAS_MIN_ANIO = 1  # Piso mínimo supuesto de compras anuales para clientes sin frecuencia histórica positiva (supuesto Avance 3)
MARGEN = 0.35  # Margen de contribución bruto supuesto del negocio minorista sobre ventas (supuesto financiero Avance 3)
TASA_DESCUENTO = 0.10  # Tasa anual de descuento (costo de oportunidad del capital) para cálculo de VPN/CLV (supuesto Avance 3)
HORIZONTE_ANIOS = 3  # Horizonte temporal de proyección del valor de vida del cliente (CLV) a 3 años (supuesto Avance 3)
CAPACIDAD = 0.20  # Restricción de capacidad operativa de contacto: 20 % superior de la cartera (Avance 2, Fase V y MODEL_CARD.md)
COSTO_CONTACTO = 2.00  # Costo operativo unitario por contacto o gestión directa en u.m. (supuesto Avance 3)
OFERTA_FIJA = 24.87  # Costo del Falso Positivo del Avance 2: 20 % de descuento sobre 2 compras al ticket medio (reportes/11_costos.csv y MODEL_CARD.md)
DESCUENTO_PROPORCIONAL = 0.20  # Tasa de descuento promocional aplicada en la oferta de retención (Avance 2, Fase V, script 11)
COMPRAS_OFERTA = 2  # Número de compras cubiertas por la oferta de retención (Avance 2, Fase V, script 11)
EFICACIA_RETENCION = 0.30  # Proporción de fugas detectadas retenidas por la oferta en riesgo alto (Avance 2, script 15_valoracion_financiera.py)
EFICACIA_BLINDAJE = 0.20  # Proporción esperada de retención adicional con campaña de blindaje (supuesto Avance 3)
EFICACIA_REACTIVACION = 0.10  # Proporción esperada de recuperación con campaña de reactivación ligera (supuesto Avance 3)
COSTO_BLINDAJE = 10.00  # Costo unitario de la intervención de blindaje en u.m. (supuesto Avance 3)
COSTO_DESARROLLO = 5.00  # Costo unitario de acciones de desarrollo/upselling sobre clientes leales en u.m. (supuesto Avance 3)
COSTO_MANTENER = 1.00  # Costo unitario de mantenimiento de baja intensidad en u.m. (supuesto Avance 3)
UPLIFT_LEALES = 0.10  # Incremento esperado en valor sobre clientes leales mediante acciones de desarrollo (supuesto Avance 3)
UMBRAL_CONGELADO = 0.320348  # Umbral operativo congelado (P80 OOF calibrado) del modelo pipeline_campeon_v1.joblib (MODEL_CARD.md)
TASA_BASE = 0.2055  # Tasa base observada de fuga (churn = 6,124 / 29,804) en datos/matriz_modelado.parquet (MODEL_CARD.md)
FECHA_REF = "2018-01-16"  # Fecha de corte de referencia del pipeline para cálculo de antigüedad (preprocesador.py y MODEL_CARD.md)

# =============================================================================
# Rangos para análisis de sensibilidad (Avance 3, Fase VI)
# =============================================================================
RANGOS_SENSIBILIDAD = {
    "EFICACIA_RETENCION": (0.15, 0.45),
    "MARGEN": (0.25, 0.45),
    "OFERTA_FIJA": (12.44, 37.31),
    "CAPACIDAD": (0.10, 0.30),
    "TASA_DESCUENTO": (0.05, 0.15),
    "HORIZONTE_ANIOS": (1, 5),
}

# Catálogo estructurado de metadatos de supuestos para trazabilidad y exportación
_CATALOGO_SUPUESTOS = [
    ("DIAS_MES", DIAS_MES, "Calendario estándar (365 / 12)"),
    ("COMPRAS_MIN_ANIO", COMPRAS_MIN_ANIO, "Supuesto operativo Avance 3 (piso anual para frecuencia cero)"),
    ("MARGEN", MARGEN, "Supuesto financiero Avance 3 (margen bruto minorista)"),
    ("TASA_DESCUENTO", TASA_DESCUENTO, "Supuesto financiero Avance 3 (tasa anual de descuento VPN)"),
    ("HORIZONTE_ANIOS", HORIZONTE_ANIOS, "Supuesto financiero Avance 3 (horizonte CLV en años)"),
    ("CAPACIDAD", CAPACIDAD, "Avance 2 Fase V / MODEL_CARD.md (top 20 % operativo)"),
    ("COSTO_CONTACTO", COSTO_CONTACTO, "Supuesto operativo Avance 3 (u.m. por contacto)"),
    ("OFERTA_FIJA", OFERTA_FIJA, "Avance 2: costo FP (20 % descuento en 2 compras al ticket medio, reportes/11_costos.csv)"),
    ("DESCUENTO_PROPORCIONAL", DESCUENTO_PROPORCIONAL, "Avance 2 Fase V (script 11_calibracion_umbral_costos.py)"),
    ("COMPRAS_OFERTA", COMPRAS_OFERTA, "Avance 2 Fase V (script 11_calibracion_umbral_costos.py)"),
    ("EFICACIA_RETENCION", EFICACIA_RETENCION, "Avance 2 (script 15_valoracion_financiera.py)"),
    ("EFICACIA_BLINDAJE", EFICACIA_BLINDAJE, "Supuesto prescriptivo Avance 3"),
    ("EFICACIA_REACTIVACION", EFICACIA_REACTIVACION, "Supuesto prescriptivo Avance 3"),
    ("COSTO_BLINDAJE", COSTO_BLINDAJE, "Supuesto prescriptivo Avance 3 (u.m. por cliente)"),
    ("COSTO_DESARROLLO", COSTO_DESARROLLO, "Supuesto prescriptivo Avance 3 (u.m. por cliente)"),
    ("COSTO_MANTENER", COSTO_MANTENER, "Supuesto prescriptivo Avance 3 (u.m. por cliente)"),
    ("UPLIFT_LEALES", UPLIFT_LEALES, "Supuesto prescriptivo Avance 3 (incremento de valor)"),
    ("UMBRAL_CONGELADO", UMBRAL_CONGELADO, "Modelo congelado pipeline_campeon_v1.joblib / MODEL_CARD.md"),
    ("TASA_BASE", TASA_BASE, "datos/matriz_modelado.parquet / MODEL_CARD.md (6,124 / 29,804)"),
    ("FECHA_REF", FECHA_REF, "scripts/preprocesador.py / MODEL_CARD.md (fecha de corte)"),
]


def construir_tabla_supuestos() -> pd.DataFrame:
    """Construye la tabla de supuestos económicos con nombre, valor, rango y fuente."""
    filas = []
    for nombre, valor, fuente in _CATALOGO_SUPUESTOS:
        if nombre in RANGOS_SENSIBILIDAD:
            minimo, maximo = RANGOS_SENSIBILIDAD[nombre]
            rango_txt = f"{minimo} a {maximo}"
        else:
            rango_txt = "Fijo"
        valor_fmt = round(valor, 6) if isinstance(valor, float) else valor
        filas.append(
            {
                "nombre": nombre,
                "valor": valor_fmt,
                "rango": rango_txt,
                "fuente": fuente,
            }
        )
    return pd.DataFrame(filas)


def exportar_supuestos(ruta_salida: Path | None = None) -> Path:
    """Exporta la tabla de supuestos a CSV UTF-8 con BOM en reportes/supuestos_avance3.csv."""
    raiz = Path(__file__).resolve().parent.parent
    destino = ruta_salida if ruta_salida is not None else raiz / "reportes" / "supuestos_avance3.csv"
    destino.parent.mkdir(parents=True, exist_ok=True)
    df_supuestos = construir_tabla_supuestos()
    df_supuestos.to_csv(destino, index=False, encoding="utf-8-sig")
    return destino


if __name__ == "__main__":
    ruta_csv = exportar_supuestos()
    print(f"Supuestos económicos exportados correctamente en: {ruta_csv}")

# Umbral económico operable hallado en Avance 3 Fase VI (UMBRAL_CONGELADO = 0.320348 se mantiene como corte de Riesgo Crítico)
UMBRAL_ECONOMICO = 0.160  # Mayor umbral con Recall OOF >= 0.80 en entrenamiento (script 27_umbral_economico.py, 2026-12-17)
