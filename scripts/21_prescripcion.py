"""Fase VII · Segmentación operativa, asignación de tácticas prescriptivas y priorización por valor neto."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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

from estilo_unitec import AZUL, CIAN, aplicar_estilo, resaltar
from supuestos_economicos import (
    COSTO_BLINDAJE,
    COSTO_CONTACTO,
    COSTO_DESARROLLO,
    COSTO_MANTENER,
    EFICACIA_BLINDAJE,
    EFICACIA_REACTIVACION,
    EFICACIA_RETENCION,
    OFERTA_FIJA,
    UMBRAL_CONGELADO,
    UMBRAL_ECONOMICO,
    UPLIFT_LEALES,
)

# Aplicar estilo gráfico institucional UNITEC (18 pt negrita, sin cuadrícula, 300 DPI)
aplicar_estilo()

# =============================================================================
# 1. Rutas y lectura de datos valorados
# =============================================================================
RUTA_CARTERA = RAIZ_PROYECTO / "datos" / "cartera_valorada.parquet"
RUTA_REPORTES = RAIZ_PROYECTO / "reportes"
RUTA_FIGURAS = RUTA_REPORTES / "figuras" / "avance3"
RUTA_REPORTES.mkdir(parents=True, exist_ok=True)
RUTA_FIGURAS.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(RUTA_CARTERA)
n_total = len(df)
mediana_ltv = float(df["ltv_proyectado"].median())

# =============================================================================
# 2. Segmentación (Tabla 6.1) usando UMBRAL_CONGELADO y UMBRAL_ECONOMICO
# =============================================================================
prob = df["prob"].to_numpy()
ltv = df["ltv_proyectado"].to_numpy()
freq = df["orderfrequency"].to_numpy()

cond_critico = prob >= UMBRAL_CONGELADO
cond_mod_alto = (prob >= UMBRAL_ECONOMICO) & (prob < UMBRAL_CONGELADO) & (ltv >= mediana_ltv)
cond_mod_bajo = (prob >= UMBRAL_ECONOMICO) & (prob < UMBRAL_CONGELADO) & (ltv < mediana_ltv)
cond_bajo_alto = (prob < UMBRAL_ECONOMICO) & (ltv >= mediana_ltv)
cond_bajo_bajo = (prob < UMBRAL_ECONOMICO) & (ltv < mediana_ltv)

segmento = np.select(
    [cond_critico, cond_mod_alto, cond_mod_bajo, cond_bajo_alto, cond_bajo_bajo],
    [
        "Riesgo Crítico",
        "Riesgo Moderado · Alto Valor",
        "Riesgo Moderado · Bajo Valor",
        "Bajo Riesgo · Alto Valor",
        "Bajo Riesgo · Bajo Valor",
    ],
    default="Bajo Riesgo · Bajo Valor",
)

# =============================================================================
# 3. Asignación de tácticas (Tabla 6.2) en orden estricto de evaluación
# =============================================================================
costo_retencion = float(COSTO_CONTACTO + OFERTA_FIJA)
valor_esp_retencion = prob * float(EFICACIA_RETENCION) * ltv
valor_neto_retencion = valor_esp_retencion - costo_retencion

# Dentro de Riesgo Crítico: 1) Retener (valor neto > 0), 2) Reactivar (freq == 0), 3) Desinvertir
tactica_retener = cond_critico & (valor_neto_retencion > 0.0)
tactica_reactivar = cond_critico & (~tactica_retener) & (freq == 0.0)
tactica_desinvertir = cond_critico & (~tactica_retener) & (~tactica_reactivar)

# Fuera de Riesgo Crítico: 4) Blindar, 5) Desarrollar, 6) Mantener
tactica_blindar = cond_mod_alto
tactica_desarrollar = cond_bajo_alto
tactica_mantener = cond_mod_bajo | cond_bajo_bajo

tactica = np.select(
    [
        tactica_retener,
        tactica_reactivar,
        tactica_desinvertir,
        tactica_blindar,
        tactica_desarrollar,
        tactica_mantener,
    ],
    ["Retener", "Reactivar", "Desinvertir", "Blindar", "Desarrollar", "Mantener"],
    default="Mantener",
)

costo = np.select(
    [
        tactica_retener,
        tactica_reactivar,
        tactica_desinvertir,
        tactica_blindar,
        tactica_desarrollar,
        tactica_mantener,
    ],
    [
        costo_retencion,
        float(COSTO_CONTACTO),
        0.0,
        float(COSTO_BLINDAJE),
        float(COSTO_DESARROLLO),
        float(COSTO_MANTENER),
    ],
    default=float(COSTO_MANTENER),
)

valor_esperado = np.select(
    [
        tactica_retener,
        tactica_reactivar,
        tactica_desinvertir,
        tactica_blindar,
        tactica_desarrollar,
        tactica_mantener,
    ],
    [
        valor_esp_retencion,
        prob * float(EFICACIA_REACTIVACION) * ltv,
        0.0,
        prob * float(EFICACIA_BLINDAJE) * ltv,
        float(UPLIFT_LEALES) * ltv,
        0.0,
    ],
    default=0.0,
)

valor_neto = valor_esperado - costo

CATALOGO_OPERATIVO = {
    "Retener": {
        "accion": "Oferta de retención personalizada (20 % en 2 compras) + contacto directo",
        "canal": "Llamada / Ejecutivo + WhatsApp",
        "responsable": "Equipo de Retención Senior",
        "plazo": "Inmediato (24–48 h)",
    },
    "Reactivar": {
        "accion": "Secuencia automatizada de reactivación ligera sin descuento agresivo",
        "canal": "Correo electrónico / Push",
        "responsable": "Automatización CRM",
        "plazo": "Corto plazo (7 días)",
    },
    "Desinvertir": {
        "accion": "Sin inversión comercial; monitoreo pasivo y salida natural",
        "canal": "Ninguno (sin contacto pago)",
        "responsable": "Gobierno de Cartera",
        "plazo": "Revisión trimestral",
    },
    "Blindar": {
        "accion": "Programa de fidelización preventiva y servicios de conveniencia",
        "canal": "Correo + Notificación en App",
        "responsable": "Gestión de Cuentas Clave",
        "plazo": "Quincenal (15 días)",
    },
    "Desarrollar": {
        "accion": "Campaña de venta cruzada y aumento de frecuencia (upselling)",
        "canal": "Correo + Recomendación Web/App",
        "responsable": "Crecimiento y Fidelización",
        "plazo": "Mensual (30 días)",
    },
    "Mantener": {
        "accion": "Comunicación digital estándar de bajo costo (boletín)",
        "canal": "Correo automatizado",
        "responsable": "Automatización CRM",
        "plazo": "Mensual / Periódico",
    },
}

df_op = df.copy()
df_op["segmento"] = segmento
df_op["tactica"] = tactica
df_op["accion"] = df_op["tactica"].map(lambda t: CATALOGO_OPERATIVO[t]["accion"])
df_op["canal"] = df_op["tactica"].map(lambda t: CATALOGO_OPERATIVO[t]["canal"])
df_op["responsable"] = df_op["tactica"].map(lambda t: CATALOGO_OPERATIVO[t]["responsable"])
df_op["plazo"] = df_op["tactica"].map(lambda t: CATALOGO_OPERATIVO[t]["plazo"])
df_op["costo"] = np.round(costo, 2)
df_op["valor_esperado"] = np.round(valor_esperado, 2)
df_op["valor_neto"] = np.round(valor_neto, 2)

# Prioridad = ranking descendente del valor neto (1 = primero en la lista)
df_op = df_op.sort_values(
    by=["valor_neto", "rar_mensual", "custid"],
    ascending=[False, False, True],
    kind="mergesort",
).reset_index(drop=True)
df_op["prioridad"] = np.arange(1, n_total + 1, dtype=int)

# =============================================================================
# 4. Exportación operativa por cliente (sin columna churn) y tablero plano
# =============================================================================
cols_cliente = [
    "custid",
    "prob",
    "segmento",
    "ingreso_mensual",
    "rar_mensual",
    "ltv_proyectado",
    "tactica",
    "accion",
    "canal",
    "responsable",
    "plazo",
    "costo",
    "valor_esperado",
    "valor_neto",
    "prioridad",
]
ruta_cliente_csv = RUTA_REPORTES / "21_prescripcion_por_cliente.csv"
df_op[cols_cliente].to_csv(ruta_cliente_csv, index=False, encoding="utf-8-sig")

cols_plano = [
    "prioridad",
    "custid",
    "city",
    "favoriteday",
    "paperlesscommunication",
    "automaticrefill",
    "doorstepdelivery",
    "avgordersize",
    "orderfrequency",
    "antiguedad_dias",
    "prob",
    "segmento",
    "tactica",
    "accion",
    "canal",
    "responsable",
    "plazo",
    "ingreso_mensual",
    "ingreso_anual",
    "rar_mensual",
    "rar_anual",
    "ltv_historico",
    "ltv_proyectado",
    "costo",
    "valor_esperado",
    "valor_neto",
]
ruta_plano_csv = RUTA_REPORTES / "21_tablero_plano.csv"
df_op[cols_plano].to_csv(ruta_plano_csv, index=False, encoding="utf-8-sig")

# =============================================================================
# 5. Resúmenes por segmento y por táctica
# =============================================================================
orden_segmentos = [
    "Riesgo Crítico",
    "Riesgo Moderado · Alto Valor",
    "Riesgo Moderado · Bajo Valor",
    "Bajo Riesgo · Alto Valor",
    "Bajo Riesgo · Bajo Valor",
]

res_seg = (
    df_op.groupby("segmento", observed=False)
    .agg(
        clientes=("custid", "size"),
        probabilidad_media=("prob", "mean"),
        tasa_fuga_observada_ref=("churn", "mean"),
        ingreso_mensual_total=("ingreso_mensual", "sum"),
        rar_mensual_total=("rar_mensual", "sum"),
        ltv_proyectado_medio=("ltv_proyectado", "mean"),
    )
    .reindex(orden_segmentos)
    .reset_index()
)
res_seg["pct_base"] = (res_seg["clientes"] / n_total) * 100.0
res_seg["probabilidad_media"] = res_seg["probabilidad_media"].round(4)
res_seg["tasa_fuga_observada_ref"] = res_seg["tasa_fuga_observada_ref"].round(4)
res_seg["pct_base"] = res_seg["pct_base"].round(2)
res_seg["ingreso_mensual_total"] = res_seg["ingreso_mensual_total"].round(2)
res_seg["rar_mensual_total"] = res_seg["rar_mensual_total"].round(2)
res_seg["ltv_proyectado_medio"] = res_seg["ltv_proyectado_medio"].round(2)

cols_seg = [
    "segmento",
    "clientes",
    "pct_base",
    "probabilidad_media",
    "tasa_fuga_observada_ref",
    "ingreso_mensual_total",
    "rar_mensual_total",
    "ltv_proyectado_medio",
]
ruta_seg_csv = RUTA_REPORTES / "21_resumen_segmentos.csv"
res_seg[cols_seg].to_csv(ruta_seg_csv, index=False, encoding="utf-8-sig")

res_tac = (
    df_op.groupby("tactica", observed=False)
    .agg(
        clientes=("custid", "size"),
        costo_total=("costo", "sum"),
        valor_esperado_total=("valor_esperado", "sum"),
        valor_neto_total=("valor_neto", "sum"),
    )
    .reset_index()
    .sort_values("valor_neto_total", ascending=False)
    .reset_index(drop=True)
)
res_tac["pct_base"] = ((res_tac["clientes"] / n_total) * 100.0).round(2)
res_tac["costo_total"] = res_tac["costo_total"].round(2)
res_tac["valor_esperado_total"] = res_tac["valor_esperado_total"].round(2)
res_tac["valor_neto_total"] = res_tac["valor_neto_total"].round(2)
res_tac["roi_tactica_pct"] = np.where(
    res_tac["costo_total"] > 0,
    ((res_tac["valor_neto_total"] / res_tac["costo_total"]) * 100.0).round(2),
    np.nan,
)

ruta_tac_csv = RUTA_REPORTES / "21_resumen_tacticas.csv"
res_tac.to_csv(ruta_tac_csv, index=False, encoding="utf-8-sig")

print("=" * 90)
print("FASE VII · SEGMENTACIÓN Y PRESCRIPCIÓN POR CLIENTE")
print("=" * 90)
print(
    f"Cortes: UMBRAL_CONGELADO={UMBRAL_CONGELADO:.6f} | UMBRAL_ECONOMICO={UMBRAL_ECONOMICO:.3f} | "
    f"Mediana LTV proyectado={mediana_ltv:.2f} u.m."
)
print("\nResumen por segmento:")
print(res_seg[cols_seg].to_string(index=False))
print("\nResumen por táctica:")
print(res_tac.to_string(index=False))

# =============================================================================
# 6. Figura 1: 21_segmentos_rar.png (flujo expuesto por segmento, Riesgo Crítico en cyan)
# =============================================================================
res_seg_fig = res_seg.sort_values("rar_mensual_total", ascending=False).reset_index(drop=True)
rar_seg_miles = res_seg_fig["rar_mensual_total"] / 1000.0
etiquetas_seg = [s.replace(" · ", "\n") for s in res_seg_fig["segmento"]]

fig_seg, ax_seg = plt.subplots(figsize=(15, 8.5))
barras_seg = ax_seg.bar(
    etiquetas_seg,
    rar_seg_miles,
    color=AZUL,
    edgecolor=AZUL,
    width=0.60,
)
et_seg = ax_seg.bar_label(barras_seg, fmt="%.1f", padding=5, fontsize=16, fontweight="bold")
idx_critico = int(res_seg_fig.index[res_seg_fig["segmento"] == "Riesgo Crítico"][0])
resaltar(barras_seg, [idx_critico], et_seg)

ax_seg.set_xlabel("Segmento estratégico (riesgo × valor)")
ax_seg.set_ylabel("Flujo mensual expuesto (miles de u.m.)")
ax_seg.set_title("Flujo mensual expuesto (RAR) por segmento (Riesgo Crítico resaltado)", pad=18)
ax_seg.set_ylim(0, rar_seg_miles.max() * 1.18)

plt.tight_layout()
ruta_fig_seg = RUTA_FIGURAS / "21_segmentos_rar.png"
fig_seg.savefig(ruta_fig_seg, dpi=300)
plt.close(fig_seg)

# =============================================================================
# 7. Figura 2: 21_valor_neto_tactica.png (barras de valor neto, negativas en gris)
# =============================================================================
GRIS_NEG = "#8A97AB"
valores_tac_miles = res_tac["valor_neto_total"] / 1000.0
colores_tac = [GRIS_NEG if v < 0 else AZUL for v in valores_tac_miles]

fig_tac, ax_tac = plt.subplots(figsize=(15, 8.5))
barras_tac = ax_tac.bar(
    res_tac["tactica"],
    valores_tac_miles,
    color=colores_tac,
    edgecolor=AZUL,
    linewidth=1.5,
    width=0.60,
)
et_tac = ax_tac.bar_label(barras_tac, fmt="%.1f", padding=5, fontsize=16, fontweight="bold")
for et in et_tac:
    et.set_color(AZUL)

ax_tac.axhline(0.0, color=AZUL, linestyle=":", linewidth=2.0)
ax_tac.set_xlabel("Táctica prescriptiva")
ax_tac.set_ylabel("Valor esperado neto (miles de u.m.)")
ax_tac.set_title("Valor esperado neto por táctica (negativas en gris)", pad=18)
y_inf = min(0.0, float(valores_tac_miles.min()))
y_sup = float(valores_tac_miles.max())
ax_tac.set_ylim(y_inf - 95.0, y_sup * 1.16)

plt.tight_layout()
ruta_fig_tac = RUTA_FIGURAS / "21_valor_neto_tactica.png"
fig_tac.savefig(ruta_fig_tac, dpi=300)
plt.close(fig_tac)

print("\nArchivos exportados:")
print(f"  - {ruta_cliente_csv}")
print(f"  - {ruta_seg_csv}")
print(f"  - {ruta_tac_csv}")
print(f"  - {ruta_plano_csv}")
print(f"  - {ruta_fig_seg}")
print(f"  - {ruta_fig_tac}")
print("=" * 90)
