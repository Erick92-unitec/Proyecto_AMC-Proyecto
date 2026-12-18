"""Pruebas de homocedasticidad, independencia (Durbin-Watson y ACF) y multicolinealidad (VIF)."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.stattools import acf
import matplotlib.pyplot as plt

# Asegurar importación del módulo institucional desde scripts/
ruta_scripts = Path(__file__).resolve().parent
if str(ruta_scripts) not in sys.path:
    sys.path.insert(0, str(ruta_scripts))

from estilo_unitec import aplicar_estilo, AZUL

# Aplicar estilo gráfico institucional UNITEC
aplicar_estilo()

# Configuración de rutas y umbrales
raiz_proyecto = ruta_scripts.parent
ruta_datos = raiz_proyecto / "ARCHIVO" / "Training_data.csv"
ruta_reportes = raiz_proyecto / "reportes"
ruta_figuras = ruta_reportes / "figuras"
ruta_reportes.mkdir(parents=True, exist_ok=True)
ruta_figuras.mkdir(parents=True, exist_ok=True)

ALFA = 0.05
UMBRAL_VIF = 5.0
SEMILLA = 42

# =========================================================================
# 1. Lectura inmutable del dataset y conversión de fechas
# =========================================================================
df = pd.read_csv(ruta_datos, encoding="utf-8-sig", dtype={"custid": str})
df["created_dt"] = pd.to_datetime(
    df["created"].astype("string"), format="%d/%m/%y", errors="coerce"
)

vars_cuantitativas = [
    "numberofemails",
    "emailopentate",
    "emailclickrate",
    "avgordersize",
    "orderfrequency",
]

print("=" * 92)
print("DIAGNÓSTICO DE HOMOCEDASTICIDAD, INDEPENDENCIA Y MULTICOLINEALIDAD (AN74202)")
print("=" * 92)
print(f"Registros cargados: {len(df):,} | Alfa = {ALFA} | Umbral VIF = {UMBRAL_VIF}")

# =========================================================================
# 2. Pruebas de homocedasticidad (Levene con mediana y Bartlett)
# =========================================================================
print("\n" + "-" * 92)
print("1. HOMOCEDASTICIDAD (LEVENE CENTER='MEDIAN' Y BARTLETT)")
print("-" * 92)

agrupaciones = [
    ("retained", sorted(df["retained"].unique().tolist())),
    ("city", sorted(df["city"].unique().tolist())),
]

filas_homocedasticidad = []

for col_grupo, niveles in agrupaciones:
    print(f"\nAgrupación por '{col_grupo}' (niveles: {niveles}):")
    for var in vars_cuantitativas:
        grupos = [
            df.loc[df[col_grupo] == nivel, var].dropna().to_numpy(dtype=float)
            for nivel in niveles
        ]
        varianzas = [float(np.var(g, ddof=1)) for g in grupos]
        var_min = min(varianzas)
        var_max = max(varianzas)
        razon_varianzas = var_max / var_min if var_min > 0 else np.inf

        stat_levene, p_levene = stats.levene(*grupos, center="median")
        stat_bartlett, p_bartlett = stats.bartlett(*grupos)

        dec_levene = (
            "Heterocedasticidad (rechaza H0)"
            if p_levene < ALFA
            else "Homocedasticidad (no rechaza H0)"
        )
        dec_bartlett = (
            "Heterocedasticidad (rechaza H0)"
            if p_bartlett < ALFA
            else "Homocedasticidad (no rechaza H0)"
        )

        filas_homocedasticidad.append(
            {
                "agrupacion": col_grupo,
                "variable": var,
                "n_grupos": len(niveles),
                "var_min": round(var_min, 6),
                "var_max": round(var_max, 6),
                "razon_varianzas": round(razon_varianzas, 4),
                "levene_estadistico": round(float(stat_levene), 4),
                "levene_p": float(p_levene),
                "decision_levene": dec_levene,
                "bartlett_estadistico": round(float(stat_bartlett), 4),
                "bartlett_p": float(p_bartlett),
                "decision_bartlett": dec_bartlett,
            }
        )

        print(
            f"  - {var}: razón var={razon_varianzas:.4f} | "
            f"Levene={stat_levene:.4f} (p={p_levene:.3e}) [{dec_levene}] | "
            f"Bartlett={stat_bartlett:.4f} (p={p_bartlett:.3e}) [{dec_bartlett}]"
        )

df_homo = pd.DataFrame(filas_homocedasticidad)
ruta_homo = ruta_reportes / "04_homocedasticidad.csv"
df_homo.to_csv(ruta_homo, index=False, encoding="utf-8-sig")

# =========================================================================
# 3. Independencia de residuos (OLS + Durbin-Watson en 3 órdenes + ACF)
# =========================================================================
print("\n" + "-" * 92)
print("2. INDEPENDENCIA DE RESIDUOS (OLS DE REFERENCIA Y DURBIN-WATSON)")
print("-" * 92)

ordenes_datos = [
    ("Orden original del archivo", df.reset_index(drop=True)),
    ("Ordenado por fecha created", df.sort_values("created_dt", kind="mergesort").reset_index(drop=True)),
    ("Barajado aleatorio (random_state=42)", df.sample(frac=1, random_state=SEMILLA).reset_index(drop=True)),
]

filas_independencia = []
residuos_originales = None

for nombre_orden, df_ord in ordenes_datos:
    X_ols = sm.add_constant(df_ord[vars_cuantitativas])
    y_ols = df_ord["retained"]
    modelo_ols = sm.OLS(y_ols, X_ols).fit()
    residuos = modelo_ols.resid
    dw_val = float(durbin_watson(residuos))

    if nombre_orden == "Orden original del archivo":
        residuos_originales = residuos.to_numpy()

    if dw_val < 1.5:
        decision_dw = "Autocorrelación positiva (DW < 1.5)"
    elif dw_val > 2.5:
        decision_dw = "Autocorrelación negativa (DW > 2.5)"
    else:
        decision_dw = "Independencia aceptable (1.5 <= DW <= 2.5)"

    filas_independencia.append(
        {
            "orden_evaluado": nombre_orden,
            "n_observaciones": int(modelo_ols.nobs),
            "r2_modelo_lineal": round(float(modelo_ols.rsquared), 6),
            "durbin_watson": round(dw_val, 6),
            "decision": decision_dw,
        }
    )

    print(
        f"  - {nombre_orden}: DW = {dw_val:.6f} | R² OLS = {modelo_ols.rsquared:.4f} -> {decision_dw}"
    )

df_indep = pd.DataFrame(filas_independencia)
ruta_indep = ruta_reportes / "04_independencia.csv"
df_indep.to_csv(ruta_indep, index=False, encoding="utf-8-sig")

# Graficar ACF de los residuos en orden original (lags 1 a 40)
n_lags = 40
valores_acf = acf(residuos_originales, nlags=n_lags, fft=True)
lags = np.arange(0, n_lags + 1)
banda_confianza = 1.96 / np.sqrt(len(residuos_originales))

fig_acf, ax_acf = plt.subplots(figsize=(14, 7))
ax_acf.vlines(lags, 0, valores_acf, color=AZUL, linewidth=2.5)
ax_acf.scatter(lags, valores_acf, color=AZUL, s=55, zorder=3)
ax_acf.axhline(0, color="#4A4A4A", linewidth=1.5)
ax_acf.axhline(
    banda_confianza,
    color="#4A4A4A",
    linestyle="--",
    linewidth=2,
    label=f"Banda 95% (±{banda_confianza:.4f})",
)
ax_acf.axhline(-banda_confianza, color="#4A4A4A", linestyle="--", linewidth=2)

ax_acf.set_title("Función de autocorrelación (ACF) de residuos en orden original", pad=15)
ax_acf.set_xlabel("Rezago (lag)")
ax_acf.set_ylabel("Autocorrelación")
ax_acf.set_xlim(-0.8, n_lags + 0.8)
ax_acf.set_ylim(-0.15, 1.08)
ax_acf.legend(frameon=True, facecolor="white", edgecolor=AZUL)

ruta_fig_acf = ruta_figuras / "04_acf_residuos.png"
fig_acf.savefig(ruta_fig_acf)
plt.close(fig_acf)

# =========================================================================
# 4. Multicolinealidad mediante Factor de Inflación de la Varianza (VIF)
# =========================================================================
print("\n" + "-" * 92)
print(f"3. MULTICOLINEALIDAD (VIF CONTRA UMBRAL DE {UMBRAL_VIF})")
print("-" * 92)

X_vif = sm.add_constant(df[vars_cuantitativas])
matriz_vif = X_vif.to_numpy(dtype=float)

filas_vif = []
for idx_col, var in enumerate(vars_cuantitativas, start=1):
    valor_vif = float(variance_inflation_factor(matriz_vif, idx_col))
    supera = valor_vif >= UMBRAL_VIF
    decision_vif = (
        f"Multicolinealidad severa (VIF >= {UMBRAL_VIF})"
        if supera
        else f"Sin multicolinealidad problemática (VIF < {UMBRAL_VIF})"
    )

    filas_vif.append(
        {
            "variable": var,
            "vif": round(valor_vif, 4),
            "umbral": UMBRAL_VIF,
            "supera_umbral": supera,
            "decision": decision_vif,
        }
    )

    print(f"  - {var}: VIF = {valor_vif:.4f} -> {decision_vif}")

df_vif = pd.DataFrame(filas_vif)
ruta_vif = ruta_reportes / "04_vif.csv"
df_vif.to_csv(ruta_vif, index=False, encoding="utf-8-sig")

# =========================================================================
# 5. Resumen de archivos exportados
# =========================================================================
print("\n" + "=" * 92)
print("ARCHIVOS EXPORTADOS")
print("=" * 92)
print(f"  - Homocedasticidad: {ruta_homo}")
print(f"  - Independencia:    {ruta_indep}")
print(f"  - VIF:              {ruta_vif}")
print(f"  - Gráfico ACF:      {ruta_fig_acf}")
print("=" * 92)
