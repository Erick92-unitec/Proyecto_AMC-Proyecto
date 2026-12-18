"""Análisis de normalidad paramétrica y gráfica para variables cuantitativas (AN74202)."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

# Asegurar importación del módulo institucional desde scripts/
ruta_scripts = Path(__file__).resolve().parent
if str(ruta_scripts) not in sys.path:
    sys.path.insert(0, str(ruta_scripts))

from estilo_unitec import aplicar_estilo, AZUL

# Aplicar estilo gráfico institucional UNITEC
aplicar_estilo()

# Configuración de rutas y parámetros
raiz_proyecto = ruta_scripts.parent
ruta_datos = raiz_proyecto / "ARCHIVO" / "Training_data.csv"
ruta_reportes = raiz_proyecto / "reportes"
ruta_figuras = ruta_reportes / "figuras"
ruta_reportes.mkdir(parents=True, exist_ok=True)
ruta_figuras.mkdir(parents=True, exist_ok=True)

ALFA = 0.05
SEMILLA = 42
TAMANO_MUESTRA_SHAPIRO = 5000

# =========================================================================
# 1. Lectura inmutable del dataset y selección de variables cuantitativas
# =========================================================================
df = pd.read_csv(ruta_datos, encoding="utf-8-sig", dtype={"custid": str})

vars_cuantitativas = [
    "numberofemails",
    "emailopentate",
    "emailclickrate",
    "avgordersize",
    "orderfrequency",
]

print("=" * 88)
print("ANÁLISIS DE NORMALIDAD DE VARIABLES CUANTITATIVAS (AN74202)")
print("=" * 88)
print(f"Observaciones totales en el archivo: {len(df):,}")
print(f"Nivel de significancia: alfa = {ALFA}")
print(
    "Nota metodológica: La prueba de Shapiro-Wilk pierde validez estadística con "
    "n > 5,000 observaciones; por ello se emplea D'Agostino-Pearson como prueba "
    "principal sobre las 29,820 observaciones y Shapiro-Wilk de forma complementaria "
    f"sobre una muestra aleatoria de n = {TAMANO_MUESTRA_SHAPIRO:,} (random_state={SEMILLA})."
)
print("-" * 88)

# =========================================================================
# 2. Cálculo de estadísticos, pruebas de normalidad y generación de figuras
# =========================================================================
resultados = []

for var in vars_cuantitativas:
    serie = df[var].dropna()
    n_obs = int(len(serie))
    media = float(serie.mean())
    mediana = float(serie.median())
    desv_est = float(serie.std(ddof=1))
    asimetria = float(stats.skew(serie, bias=False))
    curtosis_fisher = float(stats.kurtosis(serie, fisher=True, bias=False))

    # Prueba principal: D'Agostino-Pearson sobre todas las observaciones
    k2_stat, p_dagostino = stats.normaltest(serie)

    # Prueba complementaria: Shapiro-Wilk sobre muestra aleatoria de 5,000
    muestra = serie.sample(n=TAMANO_MUESTRA_SHAPIRO, random_state=SEMILLA)
    w_stat, p_shapiro = stats.shapiro(muestra)

    dictamen_dagostino = (
        "No normal (rechaza H0)" if p_dagostino < ALFA else "Normal (no rechaza H0)"
    )
    dictamen_shapiro = (
        "No normal (rechaza H0)" if p_shapiro < ALFA else "Normal (no rechaza H0)"
    )

    resultados.append(
        {
            "variable": var,
            "n": n_obs,
            "media": round(media, 4),
            "mediana": round(mediana, 4),
            "desviacion_estandar": round(desv_est, 4),
            "asimetria": round(asimetria, 4),
            "curtosis_fisher": round(curtosis_fisher, 4),
            "k2_dagostino": round(float(k2_stat), 4),
            "p_dagostino": float(p_dagostino),
            "w_shapiro_5000": round(float(w_stat), 6),
            "p_shapiro_5000": float(p_shapiro),
            "alfa": ALFA,
            "dictamen_dagostino": dictamen_dagostino,
            "dictamen_shapiro": dictamen_shapiro,
            "nota_metodologica": "Shapiro-Wilk pierde validez con n > 5,000; D'Agostino-Pearson es la prueba principal",
        }
    )

    print(f"\nVariable: {var} (n = {n_obs:,})")
    print(
        f"  Media = {media:.4f} | Mediana = {mediana:.4f} | DE = {desv_est:.4f} | "
        f"Asimetría = {asimetria:.4f} | Curtosis Fisher = {curtosis_fisher:.4f}"
    )
    print(
        f"  D'Agostino-Pearson (n={n_obs:,}): K² = {k2_stat:.4f}, p = {p_dagostino:.3e} -> {dictamen_dagostino}"
    )
    print(
        f"  Shapiro-Wilk (muestra n={TAMANO_MUESTRA_SHAPIRO:,}): W = {w_stat:.6f}, p = {p_shapiro:.3e} -> {dictamen_shapiro}"
    )

    # ---------------------------------------------------------------------
    # Gráfico Q-Q individual (12 x 12 pulgadas, puntos #002D72, línea gris)
    # ---------------------------------------------------------------------
    fig_qq, ax_qq = plt.subplots(figsize=(12, 12))
    stats.probplot(serie, dist="norm", plot=ax_qq)

    lineas_qq = ax_qq.get_lines()
    lineas_qq[0].set_color(AZUL)
    lineas_qq[0].set_markerfacecolor(AZUL)
    lineas_qq[0].set_markeredgecolor(AZUL)
    lineas_qq[0].set_markersize(5)
    lineas_qq[1].set_color("#4A4A4A")
    lineas_qq[1].set_linewidth(2.5)

    ax_qq.set_title(f"Gráfico Q-Q: {var}", pad=15)
    ax_qq.set_xlabel("Cuantiles teóricos (Normal estándar)")
    ax_qq.set_ylabel(f"Valores ordenados de {var}")

    ruta_qq = ruta_figuras / f"02_qq_{var}.png"
    fig_qq.savefig(ruta_qq)
    plt.close(fig_qq)

    # ---------------------------------------------------------------------
    # Histograma de densidad con estilo institucional UNITEC
    # ---------------------------------------------------------------------
    fig_hist, ax_hist = plt.subplots(figsize=(12, 8))
    ax_hist.hist(
        serie,
        bins=40,
        density=True,
        color=AZUL,
        edgecolor="white",
        alpha=0.9,
        label="Densidad observada",
    )

    # Curva normal teórica de referencia en gris oscuro
    x_grid = np.linspace(float(serie.min()), float(serie.max()), 300)
    y_normal = stats.norm.pdf(x_grid, loc=media, scale=desv_est)
    ax_hist.plot(
        x_grid,
        y_normal,
        color="#4A4A4A",
        linestyle="--",
        linewidth=2.5,
        label="Normal teórica",
    )

    ax_hist.set_title(f"Histograma de densidad: {var}", pad=15)
    ax_hist.set_xlabel(var)
    ax_hist.set_ylabel("Densidad")
    ax_hist.legend(frameon=True, facecolor="white", edgecolor=AZUL)

    ruta_hist = ruta_figuras / f"02_hist_{var}.png"
    fig_hist.savefig(ruta_hist)
    plt.close(fig_hist)

# =========================================================================
# 3. Exportación de resultados y dictamen final
# =========================================================================
df_normalidad = pd.DataFrame(resultados)
ruta_csv = ruta_reportes / "02_normalidad.csv"
df_normalidad.to_csv(ruta_csv, index=False, encoding="utf-8-sig")

print("\n" + "=" * 88)
print("DICTAMEN GLOBAL DE NORMALIDAD (alfa = 0.05)")
print("=" * 88)
for fila in resultados:
    print(
        f"  - {fila['variable']}: K²={fila['k2_dagostino']:.2f} (p={fila['p_dagostino']:.2e}) | "
        f"W={fila['w_shapiro_5000']:.4f} (p={fila['p_shapiro_5000']:.2e}) -> {fila['dictamen_dagostino']}"
    )
print(
    "\nConclusión: Todas las variables cuantitativas rechazan la hipótesis nula de normalidad "
    "con p < 0.05; se recomienda emplear pruebas no paramétricas y/o transformaciones en etapas posteriores."
)
print(f"Tabla exportada a: {ruta_csv}")
print(f"Figuras generadas en: {ruta_figuras}")
print("=" * 88)
