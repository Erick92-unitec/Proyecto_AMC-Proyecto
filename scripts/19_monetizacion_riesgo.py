"""Fase VI · Monetización del riesgo de fuga (RAR mensual/anual, LTV histórico/proyectado y curva de Lorenz)."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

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

from carga_modelo import cargar_modelo_congelado
from estilo_unitec import AZUL, CIAN, aplicar_estilo, resaltar
from supuestos_economicos import (
    COMPRAS_MIN_ANIO,
    DIAS_MES,
    FECHA_REF,
    HORIZONTE_ANIOS,
    MARGEN,
    TASA_DESCUENTO,
)

# Aplicar estilo gráfico institucional UNITEC (18 pt negrita, sin cuadrícula, 300 DPI)
aplicar_estilo()

# =============================================================================
# 1. Rutas y recuperación de custid alineada con matriz_modelado.parquet
# =============================================================================
RUTA_CRUDO = RAIZ_PROYECTO / "ARCHIVO" / "Training_data.csv"
RUTA_MATRIZ = RAIZ_PROYECTO / "datos" / "matriz_modelado.parquet"
RUTA_CARTERA = RAIZ_PROYECTO / "datos" / "cartera_valorada.parquet"
RUTA_REPORTES = RAIZ_PROYECTO / "reportes"
RUTA_FIGURAS = RUTA_REPORTES / "figuras" / "avance3"
RUTA_REPORTES.mkdir(parents=True, exist_ok=True)
RUTA_FIGURAS.mkdir(parents=True, exist_ok=True)


def obtener_custid_alineado(df_matriz_ref: pd.DataFrame) -> pd.Series:
    """Lee ARCHIVO/Training_data.csv (solo lectura) y replica el saneamiento de Fase IV para recuperar custid."""
    df_c = pd.read_csv(RUTA_CRUDO, encoding="utf-8-sig", dtype={"custid": str})
    for col_f in ("created", "firstorder", "lastorder"):
        txt = df_c[col_f].astype("string").str.strip()
        mask_cent = txt.isin(["1/0/00", "1/1/04"])
        df_c[col_f] = pd.to_datetime(txt, format="%d/%m/%y", errors="coerce").mask(mask_cent, pd.NaT)

    conteo = df_c["custid"].value_counts()
    ids_dup = conteo[conteo > 1].index
    etiquetas_id = df_c.groupby("custid")["retained"].transform("nunique")
    mask_contrad = df_c["custid"].isin(ids_dup) & (etiquetas_id > 1)

    df_s = df_c.loc[~mask_contrad].copy()
    df_s = df_s.sort_values(by="created", ascending=True, kind="mergesort")
    df_s = df_s.drop_duplicates(subset=["custid"], keep="last")
    df_s = df_s.sort_index().reset_index(drop=True)

    fecha_corte = pd.Timestamp(FECHA_REF)
    df_s["churn_verif"] = (1 - df_s["retained"]).astype("int64")
    df_s["antiguedad_verif"] = (fecha_corte - df_s["created"]).dt.days.astype("float64")

    assert len(df_s) == len(df_matriz_ref), "Longitud distinta entre saneamiento y matriz_modelado.parquet."
    assert (df_s["churn_verif"].to_numpy() == df_matriz_ref["churn"].to_numpy()).all(), (
        "Desalineación de etiqueta churn frente a matriz_modelado.parquet."
    )
    assert np.allclose(df_s["antiguedad_verif"].to_numpy(), df_matriz_ref["antiguedad_dias"].to_numpy()), (
        "Desalineación de antiguedad_dias frente a matriz_modelado.parquet."
    )
    return df_s["custid"].astype(str)


# =============================================================================
# 2. Carga del modelo congelado y puntaje de cartera (sin reentrenar)
# =============================================================================
modelo_congelado, _ = cargar_modelo_congelado()
metadatos = getattr(modelo_congelado, "metadatos_", {})
variables_entrada = metadatos["variables_entrada"]

df_matriz = pd.read_parquet(RUTA_MATRIZ)
X = df_matriz[variables_entrada]
y = df_matriz["churn"].astype(int)

# Identificar partición de origen (para transparencia: entrenamiento es estimación in-sample)
idx_tr, idx_te = train_test_split(
    df_matriz.index,
    test_size=0.20,
    stratify=y,
    random_state=42,
)
particion = pd.Series("entrenamiento (in-sample)", index=df_matriz.index)
particion.loc[idx_te] = "prueba (out-of-sample)"

# Puntaje de cartera con predict_proba (sin reentrenar)
prob_cartera = modelo_congelado.predict_proba(X)[:, 1]
custid_series = obtener_custid_alineado(df_matriz)

# =============================================================================
# 3. Monetización por cliente (fórmulas sección 4.1, importando supuestos_economicos.py)
# =============================================================================
compras_anio = np.maximum(COMPRAS_MIN_ANIO, df_matriz["orderfrequency"].to_numpy() * (12.0 * DIAS_MES))
ingreso_anual = df_matriz["avgordersize"].to_numpy() * compras_anio
ingreso_mensual = ingreso_anual / 12.0
rar_mensual = prob_cartera * ingreso_mensual
rar_anual = prob_cartera * ingreso_anual

antiguedad_meses = df_matriz["antiguedad_dias"].to_numpy() / DIAS_MES
ltv_historico = antiguedad_meses * ingreso_mensual * MARGEN

# Valor presente neto del margen retenido en el horizonte proyectado (t = 1..HORIZONTE_ANIOS)
factor_vpn = np.zeros_like(prob_cartera, dtype=float)
retencion_esperada = 1.0 - prob_cartera
for t_anio in range(1, int(HORIZONTE_ANIOS) + 1):
    factor_vpn += (retencion_esperada ** t_anio) / ((1.0 + TASA_DESCUENTO) ** t_anio)
ltv_proyectado = ingreso_anual * MARGEN * factor_vpn

df_cartera = pd.DataFrame(
    {
        "custid": custid_series,
        "prob": prob_cartera,
        "particion": particion.to_numpy(),
        "avgordersize": df_matriz["avgordersize"].to_numpy(),
        "orderfrequency": df_matriz["orderfrequency"].to_numpy(),
        "dias_a_1a_compra": df_matriz["dias_a_1a_compra"].to_numpy(),
        "antiguedad_dias": df_matriz["antiguedad_dias"].to_numpy(),
        "city": df_matriz["city"].to_numpy(),
        "favoriteday": df_matriz["favoriteday"].to_numpy(),
        "paperlesscommunication": df_matriz["paperlesscommunication"].to_numpy(),
        "automaticrefill": df_matriz["automaticrefill"].to_numpy(),
        "doorstepdelivery": df_matriz["doorstepdelivery"].to_numpy(),
        "compras_anio": compras_anio,
        "ingreso_anual": ingreso_anual,
        "ingreso_mensual": ingreso_mensual,
        "rar_mensual": rar_mensual,
        "rar_anual": rar_anual,
        "ltv_historico": ltv_historico,
        "ltv_proyectado": ltv_proyectado,
        "churn": y.to_numpy(),
    }
)

# Guardar datos/cartera_valorada.parquet
df_cartera.to_parquet(RUTA_CARTERA, index=False)

# =============================================================================
# 4. Resumen de cartera y análisis de concentración (curva de Lorenz)
# =============================================================================
ing_mensual_total = float(df_cartera["ingreso_mensual"].sum())
rar_mensual_total = float(df_cartera["rar_mensual"].sum())
pct_rar_sobre_ingreso = (rar_mensual_total / ing_mensual_total) * 100.0
rar_anual_total = float(df_cartera["rar_anual"].sum())

ing_mensual_media = float(df_cartera["ingreso_mensual"].mean())
ing_mensual_mediana = float(df_cartera["ingreso_mensual"].median())

ltv_hist_total = float(df_cartera["ltv_historico"].sum())
ltv_hist_media = float(df_cartera["ltv_historico"].mean())
ltv_hist_mediana = float(df_cartera["ltv_historico"].median())

ltv_proy_total = float(df_cartera["ltv_proyectado"].sum())
ltv_proy_media = float(df_cartera["ltv_proyectado"].mean())
ltv_proy_mediana = float(df_cartera["ltv_proyectado"].median())

ltv_proy_retenidos = float(df_cartera.loc[df_cartera["churn"] == 0, "ltv_proyectado"].mean())
ltv_proy_fugados = float(df_cartera.loc[df_cartera["churn"] == 1, "ltv_proyectado"].mean())
tasa_retencion_obs = float((1 - df_cartera["churn"]).mean())

# Concentración de Lorenz (clientes ordenados de menor a mayor RAR para la curva clásica)
n_clientes = len(df_cartera)
rar_asc = np.sort(df_cartera["rar_mensual"].to_numpy())
cum_clientes_asc = np.concatenate(([0.0], np.arange(1, n_clientes + 1) / n_clientes))
cum_rar_asc = np.concatenate(([0.0], np.cumsum(rar_asc) / rar_mensual_total))
gini_rar = float(1.0 - 2.0 * np.trapezoid(cum_rar_asc, cum_clientes_asc))

# Porcentaje del extremo superior de clientes que concentra 50 % y 80 % del RAR
rar_desc = rar_asc[::-1]
cum_rar_desc = np.cumsum(rar_desc) / rar_mensual_total
idx_50 = int(np.searchsorted(cum_rar_desc, 0.50))
idx_80 = int(np.searchsorted(cum_rar_desc, 0.80))
pct_clientes_top_50_rar = ((idx_50 + 1) / n_clientes) * 100.0
pct_clientes_top_80_rar = ((idx_80 + 1) / n_clientes) * 100.0

filas_resumen = [
    ["Puntaje de cartera (nota metodológica)", "Estimación in-sample en 80 % entrenamiento y out-of-sample en 20 % prueba", "texto"],
    ["Clientes en cartera valorada", n_clientes, "clientes"],
    ["Tasa de retención observada", round(tasa_retencion_obs * 100.0, 2), "%"],
    ["Ingreso mensual total de cartera", round(ing_mensual_total, 2), "u.m./mes"],
    ["Flujo mensual expuesto (RAR mensual total)", round(rar_mensual_total, 2), "u.m./mes"],
    ["Porcentaje del flujo mensual expuesto sobre ingreso", round(pct_rar_sobre_ingreso, 2), "%"],
    ["Flujo anual expuesto (RAR anual total)", round(rar_anual_total, 2), "u.m./año"],
    ["Ingreso mensual medio por cliente", round(ing_mensual_media, 2), "u.m./mes"],
    ["Ingreso mensual mediano por cliente", round(ing_mensual_mediana, 2), "u.m./mes"],
    ["LTV histórico total", round(ltv_hist_total, 2), "u.m."],
    ["LTV histórico medio", round(ltv_hist_media, 2), "u.m."],
    ["LTV histórico mediano", round(ltv_hist_mediana, 2), "u.m."],
    ["LTV proyectado total (horizonte 3 años)", round(ltv_proy_total, 2), "u.m."],
    ["LTV proyectado medio", round(ltv_proy_media, 2), "u.m."],
    ["LTV proyectado mediano", round(ltv_proy_mediana, 2), "u.m."],
    ["LTV proyectado medio: clientes retenidos (churn = 0)", round(ltv_proy_retenidos, 2), "u.m."],
    ["LTV proyectado medio: clientes fugados (churn = 1)", round(ltv_proy_fugados, 2), "u.m."],
    ["Coeficiente de Gini del flujo expuesto (RAR)", round(gini_rar, 4), "índice (0 a 1)"],
    ["% de clientes superiores que concentra el 50 % del RAR", round(pct_clientes_top_50_rar, 2), "%"],
    ["% de clientes superiores que concentra el 80 % del RAR", round(pct_clientes_top_80_rar, 2), "%"],
]

df_resumen = pd.DataFrame(filas_resumen, columns=["concepto", "valor", "unidad"])
df_resumen["valor"] = df_resumen["valor"].astype(object)
ruta_resumen_csv = RUTA_REPORTES / "19_monetizacion_resumen.csv"
df_resumen.to_csv(ruta_resumen_csv, index=False, encoding="utf-8-sig")

print("=" * 88)
print("FASE VI · MONETIZACIÓN DEL RIESGO DE FUGA (PUNTAJE DE CARTERA)")
print("=" * 88)
print("Nota: puntaje de cartera = predict_proba congelado (in-sample en 80 % train, out-of-sample en 20 % test).")
print(df_resumen.to_string(index=False))

# =============================================================================
# 5. Figura 1: 19_rar_por_decil.png (flujo expuesto por decil de probabilidad)
# =============================================================================
df_cartera["decil_prob"] = pd.qcut(
    df_cartera["prob"].rank(method="first"),
    q=10,
    labels=[f"D{i}" for i in range(1, 11)],
)
res_decil = (
    df_cartera.groupby("decil_prob", observed=False)
    .agg(
        clientes=("custid", "size"),
        prob_media=("prob", "mean"),
        rar_mensual_total=("rar_mensual", "sum"),
    )
    .reset_index()
)

fig_dec, ax_dec = plt.subplots(figsize=(15, 8.5))
valores_miles = res_decil["rar_mensual_total"] / 1000.0
barras_dec = ax_dec.bar(
    res_decil["decil_prob"].astype(str),
    valores_miles,
    color=AZUL,
    edgecolor=AZUL,
    width=0.65,
)
etiquetas_dec = ax_dec.bar_label(
    barras_dec,
    fmt="%.1f",
    padding=5,
    fontsize=16,
    fontweight="bold",
)
# Resaltar el decil superior (D10) en cyan con etiquetas en #002D72
resaltar(barras_dec, [len(res_decil) - 1], etiquetas_dec)

ax_dec.set_xlabel("Decil de puntaje de cartera (D1 = menor riesgo, D10 = mayor riesgo)")
ax_dec.set_ylabel("Flujo mensual expuesto (miles de u.m.)")
ax_dec.set_title("Flujo mensual expuesto (RAR) por decil de probabilidad calibrada", pad=18)
ax_dec.set_ylim(0, valores_miles.max() * 1.18)

plt.tight_layout()
ruta_fig_dec = RUTA_FIGURAS / "19_rar_por_decil.png"
fig_dec.savefig(ruta_fig_dec, dpi=300)
plt.close(fig_dec)

# =============================================================================
# 6. Figura 2: 19_lorenz_rar.png (curva de Lorenz del flujo expuesto)
# =============================================================================
# Muestreo uniforme sobre la curva para renderizado ligero y nítido a 300 DPI
paso_plot = max(1, n_clientes // 1000)
x_lorenz = cum_clientes_asc[::paso_plot] * 100.0
y_lorenz = cum_rar_asc[::paso_plot] * 100.0
if x_lorenz[-1] != 100.0:
    x_lorenz = np.append(x_lorenz, 100.0)
    y_lorenz = np.append(y_lorenz, 100.0)

fig_lor, ax_lor = plt.subplots(figsize=(13, 9))
ax_lor.plot(
    [0, 100],
    [0, 100],
    color="#4A4A4A",
    linestyle="--",
    linewidth=2.4,
    label="Distribución uniforme (igualdad)",
)
ax_lor.plot(
    x_lorenz,
    y_lorenz,
    color=AZUL,
    linewidth=3.4,
    label=f"Curva de Lorenz del RAR (Gini = {gini_rar:.3f})",
)

# Puntos de concentración superior (50 % y 80 % del riesgo acumulado desde el extremo superior)
x_p50 = 100.0 - pct_clientes_top_50_rar
y_p50 = 50.0
x_p80 = 100.0 - pct_clientes_top_80_rar
y_p80 = 20.0

ax_lor.scatter(
    [x_p80, x_p50],
    [y_p80, y_p50],
    color=CIAN,
    edgecolor=AZUL,
    linewidth=2.2,
    s=150,
    zorder=6,
)

ax_lor.annotate(
    f"Top {pct_clientes_top_50_rar:.1f}% de clientes\nconcentra 50 % del RAR",
    xy=(x_p50, y_p50),
    xytext=(54.0, 45.0),
    color=AZUL,
    fontsize=16,
    fontweight="bold",
    arrowprops=dict(arrowstyle="->", color=AZUL, lw=2.0),
)
ax_lor.annotate(
    f"Top {pct_clientes_top_80_rar:.1f}% de clientes\nconcentra 80 % del RAR",
    xy=(x_p80, y_p80),
    xytext=(40.0, 22.0),
    color=AZUL,
    fontsize=16,
    fontweight="bold",
    arrowprops=dict(arrowstyle="->", color=AZUL, lw=2.0),
)

ax_lor.set_xlabel("% acumulado de clientes (ordenados de menor a mayor RAR)")
ax_lor.set_ylabel("% acumulado del flujo mensual expuesto (RAR)")
ax_lor.set_title("Concentración del riesgo de ingresos: curva de Lorenz", pad=18)
ax_lor.set_xlim(0, 100)
ax_lor.set_ylim(0, 100)
ax_lor.legend(frameon=True, facecolor="white", edgecolor=AZUL, fontsize=15, loc="upper left")

plt.tight_layout()
ruta_fig_lor = RUTA_FIGURAS / "19_lorenz_rar.png"
fig_lor.savefig(ruta_fig_lor, dpi=300)
plt.close(fig_lor)

print("\nArchivos generados:")
print(f"  - {ruta_resumen_csv}")
print(f"  - {RUTA_CARTERA} ({len(df_cartera):,} x {df_cartera.shape[1]})")
print(f"  - {ruta_fig_dec}")
print(f"  - {ruta_fig_lor}")
print("=" * 88)
