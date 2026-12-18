"""Fase VII · Evaluación económica de estrategias de campaña, punto de equilibrio y análisis tornado."""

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
    CAPACIDAD,
    COMPRAS_OFERTA,
    COSTO_CONTACTO,
    DESCUENTO_PROPORCIONAL,
    EFICACIA_RETENCION,
    HORIZONTE_ANIOS,
    MARGEN,
    OFERTA_FIJA,
    RANGOS_SENSIBILIDAD,
    TASA_DESCUENTO,
)

# Aplicar estilo gráfico institucional UNITEC (18 pt negrita, sin cuadrícula, 300 DPI)
aplicar_estilo()

# =============================================================================
# 1. Rutas, lectura de cartera valorada y parámetros base importados
# =============================================================================
RUTA_CARTERA = RAIZ_PROYECTO / "datos" / "cartera_valorada.parquet"
RUTA_REPORTES = RAIZ_PROYECTO / "reportes"
RUTA_FIGURAS = RUTA_REPORTES / "figuras" / "avance3"
RUTA_REPORTES.mkdir(parents=True, exist_ok=True)
RUTA_FIGURAS.mkdir(parents=True, exist_ok=True)

df_cartera = pd.read_parquet(RUTA_CARTERA)
n_total_cartera = len(df_cartera)

PARAMETROS_BASE = {
    "CAPACIDAD": float(CAPACIDAD),
    "COSTO_CONTACTO": float(COSTO_CONTACTO),
    "OFERTA_FIJA": float(OFERTA_FIJA),
    "DESCUENTO_PROPORCIONAL": float(DESCUENTO_PROPORCIONAL),
    "COMPRAS_OFERTA": int(COMPRAS_OFERTA),
    "EFICACIA_RETENCION": float(EFICACIA_RETENCION),
    "MARGEN": float(MARGEN),
    "TASA_DESCUENTO": float(TASA_DESCUENTO),
    "HORIZONTE_ANIOS": int(HORIZONTE_ANIOS),
}


def calcular_ltv_proyectado(df: pd.DataFrame, parametros: dict) -> np.ndarray:
    """Recalcula el LTV proyectado según margen, tasa de descuento y horizonte vigentes."""
    prob = df["prob"].to_numpy()
    ingreso_anual = df["ingreso_anual"].to_numpy()
    margen = float(parametros["MARGEN"])
    tasa_desc = float(parametros["TASA_DESCUENTO"])
    horizonte = int(round(parametros["HORIZONTE_ANIOS"]))

    factor_vpn = np.zeros_like(prob, dtype=float)
    retencion = 1.0 - prob
    for t_anio in range(1, horizonte + 1):
        factor_vpn += (retencion ** t_anio) / ((1.0 + tasa_desc) ** t_anio)
    return ingreso_anual * margen * factor_vpn


def evaluar_campana(parametros: dict, orden: str) -> dict:
    """Evalúa una campaña seleccionando n = round(CAPACIDAD × N) clientes según 'orden'."""
    if orden not in ("aleatorio", "probabilidad", "valor_esperado"):
        raise ValueError(f"Orden no reconocido: {orden}")

    n_contactos = int(round(float(parametros["CAPACIDAD"]) * n_total_cartera))
    eficacia = float(parametros["EFICACIA_RETENCION"])
    costo_contacto = float(parametros["COSTO_CONTACTO"])
    oferta_fija = float(parametros["OFERTA_FIJA"])
    desc_prop = float(parametros["DESCUENTO_PROPORCIONAL"])
    compras_of = float(parametros["COMPRAS_OFERTA"])

    ltv_vec = calcular_ltv_proyectado(df_cartera, parametros)
    prob_vec = df_cartera["prob"].to_numpy()
    churn_vec = df_cartera["churn"].to_numpy()
    ticket_vec = df_cartera["avgordersize"].to_numpy()

    if orden == "aleatorio":
        # Valor esperado exacto de una muestra aleatoria sin sortear (medias × n)
        fugas_esperadas = float(prob_vec.mean() * n_contactos)
        fugas_reales_ref = float(churn_vec.mean() * n_contactos)
        salvamentos_esperados = float(fugas_esperadas * eficacia)
        beneficio = float((prob_vec * eficacia * ltv_vec).mean() * n_contactos)
        costo_fijo = float(n_contactos * (costo_contacto + oferta_fija))
        costo_proporcional = float(
            n_contactos * (costo_contacto + desc_prop * compras_of * ticket_vec.mean())
        )
    else:
        criterio = prob_vec if orden == "probabilidad" else (prob_vec * ltv_vec)
        # Orden descendente determinista preservando orden original ante empates
        idx_top = np.argsort(-criterio, kind="mergesort")[:n_contactos]
        prob_sel = prob_vec[idx_top]
        churn_sel = churn_vec[idx_top]
        ltv_sel = ltv_vec[idx_top]
        ticket_sel = ticket_vec[idx_top]

        fugas_esperadas = float(prob_sel.sum())
        fugas_reales_ref = float(churn_sel.sum())
        salvamentos_esperados = float((prob_sel * eficacia).sum())
        beneficio = float((prob_sel * eficacia * ltv_sel).sum())
        costo_fijo = float(n_contactos * (costo_contacto + oferta_fija))
        costo_proporcional = float(
            np.sum(costo_contacto + desc_prop * compras_of * ticket_sel)
        )

    beneficio_neto_fijo = float(beneficio - costo_fijo)
    beneficio_neto_prop = float(beneficio - costo_proporcional)
    roi_fijo_pct = float((beneficio_neto_fijo / costo_fijo) * 100.0) if costo_fijo > 0 else np.nan
    roi_prop_pct = float((beneficio_neto_prop / costo_proporcional) * 100.0) if costo_proporcional > 0 else np.nan
    costo_salv_fijo = float(costo_fijo / salvamentos_esperados) if salvamentos_esperados > 0 else np.nan
    costo_salv_prop = float(costo_proporcional / salvamentos_esperados) if salvamentos_esperados > 0 else np.nan

    return {
        "estrategia": orden,
        "contactos": n_contactos,
        "fugas_esperadas": round(fugas_esperadas, 2),
        "fugas_reales_referencia": round(fugas_reales_ref, 2),
        "salvamentos_esperados": round(salvamentos_esperados, 2),
        "beneficio_bruto": round(beneficio, 2),
        "costo_fijo": round(costo_fijo, 2),
        "costo_proporcional": round(costo_proporcional, 2),
        "beneficio_neto_fijo": round(beneficio_neto_fijo, 2),
        "beneficio_neto_proporcional": round(beneficio_neto_prop, 2),
        "roi_fijo_pct": round(roi_fijo_pct, 2),
        "roi_proporcional_pct": round(roi_prop_pct, 2),
        "costo_por_salvamento_fijo": round(costo_salv_fijo, 2),
        "costo_por_salvamento_proporcional": round(costo_salv_prop, 2),
    }


# =============================================================================
# 2. Evaluación de las tres estrategias y punto de equilibrio (pasos de 0.005)
# =============================================================================
estrategias = ["aleatorio", "probabilidad", "valor_esperado"]
malla_eficacia = np.round(np.arange(0.0, 1.0001, 0.005), 3)


def buscar_punto_equilibrio(orden: str, metodo: str) -> float:
    """Encuentra la menor eficacia en pasos de 0.005 donde ROI >= 0."""
    clave_roi = "roi_fijo_pct" if metodo == "fijo" else "roi_proporcional_pct"
    for ef in malla_eficacia:
        params_prueba = dict(PARAMETROS_BASE, EFICACIA_RETENCION=float(ef))
        res = evaluar_campana(params_prueba, orden)
        if res[clave_roi] >= 0.0:
            return float(ef)
    return float("nan")


filas_estrategias = []
for est in estrategias:
    res_est = evaluar_campana(PARAMETROS_BASE, est)
    res_est["equilibrio_eficacia_fijo"] = buscar_punto_equilibrio(est, "fijo")
    res_est["equilibrio_eficacia_proporcional"] = buscar_punto_equilibrio(est, "proporcional")
    filas_estrategias.append(res_est)

df_estrategias = pd.DataFrame(filas_estrategias)
ruta_est_csv = RUTA_REPORTES / "20_roi_estrategias.csv"
df_estrategias.to_csv(ruta_est_csv, index=False, encoding="utf-8-sig")

print("=" * 90)
print("FASE VII · EVALUACIÓN ECONÓMICA Y ROI DE CAMPAÑA (CAPACIDAD = 20 %)")
print("=" * 90)
print(df_estrategias.to_string(index=False))

# =============================================================================
# 3. Análisis de sensibilidad tipo tornado (costo fijo, 2 estrategias)
# =============================================================================
etiquetas_param = {
    "EFICACIA_RETENCION": "Eficacia de retención",
    "MARGEN": "Margen bruto",
    "OFERTA_FIJA": "Costo de oferta fija",
    "CAPACIDAD": "Capacidad de contacto",
    "TASA_DESCUENTO": "Tasa de descuento",
    "HORIZONTE_ANIOS": "Horizonte (años)",
}

filas_sens = []
for est in ("probabilidad", "valor_esperado"):
    roi_base = float(evaluar_campana(PARAMETROS_BASE, est)["roi_fijo_pct"])
    for nombre_p, (val_min, val_max) in RANGOS_SENSIBILIDAD.items():
        params_min = dict(PARAMETROS_BASE)
        params_min[nombre_p] = val_min
        roi_en_min = float(evaluar_campana(params_min, est)["roi_fijo_pct"])

        params_max = dict(PARAMETROS_BASE)
        params_max[nombre_p] = val_max
        roi_en_max = float(evaluar_campana(params_max, est)["roi_fijo_pct"])

        roi_bajo = min(roi_en_min, roi_en_max)
        roi_alto = max(roi_en_min, roi_en_max)
        amplitud = roi_alto - roi_bajo

        filas_sens.append(
            {
                "estrategia": est,
                "parametro": nombre_p,
                "etiqueta_parametro": etiquetas_param.get(nombre_p, nombre_p),
                "valor_base": PARAMETROS_BASE[nombre_p],
                "valor_min": val_min,
                "valor_max": val_max,
                "roi_base_pct": round(roi_base, 2),
                "roi_en_min_pct": round(roi_en_min, 2),
                "roi_en_max_pct": round(roi_en_max, 2),
                "roi_bajo_pct": round(roi_bajo, 2),
                "roi_alto_pct": round(roi_alto, 2),
                "amplitud_pp": round(amplitud, 2),
            }
        )

df_sens = pd.DataFrame(filas_sens)
ruta_sens_csv = RUTA_REPORTES / "20_sensibilidad.csv"
df_sens.to_csv(ruta_sens_csv, index=False, encoding="utf-8-sig")

print("\nSensibilidad tipo tornado (ROI % con costo fijo):")
print(
    df_sens[
        ["estrategia", "parametro", "roi_base_pct", "roi_en_min_pct", "roi_en_max_pct", "amplitud_pp"]
    ].to_string(index=False)
)

# =============================================================================
# 4. Figura 1: 20_roi_estrategias.png (barras de ROI por estrategia y método)
# =============================================================================
nombres_est_plot = ["Aleatorio\n(sin modelo)", "Por probabilidad\n(solo riesgo)", "Por valor esperado\n(riesgo × LTV)"]
x_pos = np.arange(len(df_estrategias))
ancho = 0.36

fig_roi, ax_roi = plt.subplots(figsize=(15, 8.5))
barras_fijo = ax_roi.bar(
    x_pos - ancho / 2,
    df_estrategias["roi_fijo_pct"],
    width=ancho,
    color=AZUL,
    edgecolor=AZUL,
    label="Costo fijo",
)
barras_prop = ax_roi.bar(
    x_pos + ancho / 2,
    df_estrategias["roi_proporcional_pct"],
    width=ancho,
    color="#5B7DB1",
    edgecolor=AZUL,
    hatch="//",
    label="Costo proporcional",
)

et_fijo = ax_roi.bar_label(barras_fijo, fmt="%.1f%%", padding=5, fontsize=15, fontweight="bold")
et_prop = ax_roi.bar_label(barras_prop, fmt="%.1f%%", padding=5, fontsize=15, fontweight="bold")

# Resaltar en cyan #00FFFF la estrategia de valor esperado (índice 2) manteniendo etiquetas en #002D72
resaltar(barras_fijo, [2], et_fijo)
resaltar(barras_prop, [2], et_prop)

ax_roi.axhline(0.0, color=AZUL, linestyle=":", linewidth=2.0)
ax_roi.set_xticks(x_pos, nombres_est_plot)
ax_roi.set_ylabel("Retorno sobre inversión (ROI %)")
ax_roi.set_title("ROI de campaña por estrategia de selección y método de costo", pad=18)
y_min_roi = min(0.0, float(df_estrategias[["roi_fijo_pct", "roi_proporcional_pct"]].min().min()))
y_max_roi = float(df_estrategias[["roi_fijo_pct", "roi_proporcional_pct"]].max().max())
ax_roi.set_ylim(y_min_roi - 25.0, y_max_roi * 1.18)
ax_roi.legend(frameon=True, facecolor="white", edgecolor=AZUL, fontsize=15, loc="upper left")

plt.tight_layout()
ruta_fig_roi = RUTA_FIGURAS / "20_roi_estrategias.png"
fig_roi.savefig(ruta_fig_roi, dpi=300)
plt.close(fig_roi)

# =============================================================================
# 5. Figuras 2 y 3: 20_tornado_probabilidad.png y 20_tornado_valor.png
# =============================================================================
def graficar_tornado(estrategia_obj: str, titulo_fig: str, ruta_salida: Path) -> None:
    """Genera un gráfico tornado horizontal ordenado por amplitud con el ROI base como línea vertical."""
    sub_t = (
        df_sens[df_sens["estrategia"] == estrategia_obj]
        .sort_values("amplitud_pp", ascending=True)
        .reset_index(drop=True)
    )
    roi_ref = float(sub_t["roi_base_pct"].iloc[0])
    pos_y = np.arange(len(sub_t))
    anchos = sub_t["roi_alto_pct"] - sub_t["roi_bajo_pct"]

    fig_t, ax_t = plt.subplots(figsize=(15, 8.5))
    ax_t.barh(
        pos_y,
        anchos,
        left=sub_t["roi_bajo_pct"],
        color=AZUL,
        edgecolor=AZUL,
        height=0.62,
    )
    ax_t.axvline(
        roi_ref,
        color=CIAN,
        linestyle="-",
        linewidth=3.2,
        label=f"ROI base = {roi_ref:.1f}%",
        zorder=5,
    )
    ax_t.axvline(0.0, color="#4A4A4A", linestyle=":", linewidth=2.0, label="Equilibrio (0 %)")

    rango_x = float(sub_t["roi_alto_pct"].max() - min(0.0, sub_t["roi_bajo_pct"].min()))
    pad_txt = max(rango_x * 0.015, 2.0)

    for i, r in sub_t.iterrows():
        ax_t.text(
            float(r["roi_bajo_pct"]) - pad_txt,
            i,
            f"{r['roi_bajo_pct']:.1f}%",
            va="center",
            ha="right",
            color=AZUL,
            fontsize=15,
            fontweight="bold",
        )
        ax_t.text(
            float(r["roi_alto_pct"]) + pad_txt,
            i,
            f"{r['roi_alto_pct']:.1f}%",
            va="center",
            ha="left",
            color=AZUL,
            fontsize=15,
            fontweight="bold",
        )

    etiquetas_y = [
        f"{r['etiqueta_parametro']}\n[{r['valor_min']} – {r['valor_max']}]"
        for _, r in sub_t.iterrows()
    ]
    ax_t.set_yticks(pos_y, etiquetas_y)
    ax_t.set_xlabel("ROI con costo fijo (%)")
    ax_t.set_title(titulo_fig, pad=18)
    x_izq = min(0.0, float(sub_t["roi_bajo_pct"].min())) - rango_x * 0.16
    x_der = float(sub_t["roi_alto_pct"].max()) + rango_x * 0.16
    ax_t.set_xlim(x_izq, x_der)
    ax_t.legend(frameon=True, facecolor="white", edgecolor=AZUL, fontsize=15, loc="lower right")

    plt.tight_layout()
    fig_t.savefig(ruta_salida, dpi=300)
    plt.close(fig_t)


ruta_fig_torn_prob = RUTA_FIGURAS / "20_tornado_probabilidad.png"
ruta_fig_torn_val = RUTA_FIGURAS / "20_tornado_valor.png"

graficar_tornado(
    "probabilidad",
    "Análisis tornado del ROI: selección por probabilidad",
    ruta_fig_torn_prob,
)
graficar_tornado(
    "valor_esperado",
    "Análisis tornado del ROI: selección por valor esperado",
    ruta_fig_torn_val,
)

print("\nArchivos exportados:")
print(f"  - {ruta_est_csv}")
print(f"  - {ruta_sens_csv}")
print(f"  - {ruta_fig_roi}")
print(f"  - {ruta_fig_torn_prob}")
print(f"  - {ruta_fig_torn_val}")
print("=" * 90)
