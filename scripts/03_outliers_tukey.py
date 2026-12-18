"""Detección de valores atípicos mediante el criterio de cercos de Tukey (AN74202)."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Asegurar importación del módulo institucional desde scripts/
ruta_scripts = Path(__file__).resolve().parent
if str(ruta_scripts) not in sys.path:
    sys.path.insert(0, str(ruta_scripts))

from estilo_unitec import aplicar_estilo, AZUL

# Aplicar estilo gráfico institucional UNITEC
aplicar_estilo()

# Configuración de rutas del proyecto
raiz_proyecto = ruta_scripts.parent
ruta_datos = raiz_proyecto / "ARCHIVO" / "Training_data.csv"
ruta_reportes = raiz_proyecto / "reportes"
ruta_figuras = ruta_reportes / "figuras"
ruta_reportes.mkdir(parents=True, exist_ok=True)
ruta_figuras.mkdir(parents=True, exist_ok=True)

# =========================================================================
# 1. Lectura inmutable del dataset sin modificar ni eliminar observaciones
# =========================================================================
df = pd.read_csv(ruta_datos, encoding="utf-8-sig", dtype={"custid": str})
n_total = len(df)

vars_cuantitativas = [
    "numberofemails",
    "emailopentate",
    "emailclickrate",
    "avgordersize",
    "orderfrequency",
]

print("=" * 94)
print("DETECCIÓN DE OUTLIERS DE TUKEY (CERCOS 1.5·IQR Y 3.0·IQR) - AN74202")
print("=" * 94)
print(f"Total de observaciones evaluadas (sin eliminación de datos): {n_total:,}\n")

# =========================================================================
# 2. Cálculo de cuartiles, cercos de Tukey, tasas de retención y boxplots
# =========================================================================
filas_resultados = []

for var in vars_cuantitativas:
    serie = df[var]
    q1 = float(serie.quantile(0.25))
    mediana = float(serie.quantile(0.50))
    q3 = float(serie.quantile(0.75))
    iqr = q3 - q1

    # Cercos moderados (1.5 * IQR) y extremos (3.0 * IQR)
    cerco_inf_1_5 = q1 - 1.5 * iqr
    cerco_sup_1_5 = q3 + 1.5 * iqr
    cerco_inf_3_0 = q1 - 3.0 * iqr
    cerco_sup_3_0 = q3 + 3.0 * iqr

    # Clasificación de observaciones (sin modificar el DataFrame original)
    mask_outlier_total = (serie < cerco_inf_1_5) | (serie > cerco_sup_1_5)
    mask_extremo = (serie < cerco_inf_3_0) | (serie > cerco_sup_3_0)
    mask_moderado = mask_outlier_total & (~mask_extremo)
    mask_inlier = ~mask_outlier_total

    n_tot_out = int(mask_outlier_total.sum())
    pct_tot_out = (n_tot_out / n_total) * 100
    n_moderados = int(mask_moderado.sum())
    pct_moderados = (n_moderados / n_total) * 100
    n_extremos = int(mask_extremo.sum())
    pct_extremos = (n_extremos / n_total) * 100

    # Tasas de retención dentro (outliers) y fuera (no outliers)
    ret_en_outliers = (
        float(df.loc[mask_outlier_total, "retained"].mean() * 100)
        if n_tot_out > 0
        else np.nan
    )
    ret_no_outliers = (
        float(df.loc[mask_inlier, "retained"].mean() * 100)
        if int(mask_inlier.sum()) > 0
        else np.nan
    )
    ret_extremos = (
        float(df.loc[mask_extremo, "retained"].mean() * 100)
        if n_extremos > 0
        else np.nan
    )

    filas_resultados.append(
        {
            "variable": var,
            "n": n_total,
            "q1": round(q1, 6),
            "mediana": round(mediana, 6),
            "q3": round(q3, 6),
            "iqr": round(iqr, 6),
            "cerco_inferior_1_5": round(cerco_inf_1_5, 6),
            "cerco_superior_1_5": round(cerco_sup_1_5, 6),
            "cerco_inferior_3_0": round(cerco_inf_3_0, 6),
            "cerco_superior_3_0": round(cerco_sup_3_0, 6),
            "n_outliers_moderados": n_moderados,
            "pct_outliers_moderados": round(pct_moderados, 4),
            "n_outliers_extremos": n_extremos,
            "pct_outliers_extremos": round(pct_extremos, 4),
            "n_outliers_totales": n_tot_out,
            "pct_outliers_totales": round(pct_tot_out, 4),
            "retencion_en_outliers_pct": (
                round(ret_en_outliers, 2) if not np.isnan(ret_en_outliers) else np.nan
            ),
            "retencion_fuera_outliers_pct": (
                round(ret_no_outliers, 2) if not np.isnan(ret_no_outliers) else np.nan
            ),
            "retencion_extremos_pct": (
                round(ret_extremos, 2) if not np.isnan(ret_extremos) else np.nan
            ),
        }
    )

    print(f"Variable: {var}")
    print(
        f"  Q1 = {q1:.4f} | Mediana = {mediana:.4f} | Q3 = {q3:.4f} | IQR = {iqr:.4f}"
    )
    print(
        f"  Cercos 1.5·IQR: [{cerco_inf_1_5:.4f}, {cerco_sup_1_5:.4f}] | "
        f"Cercos 3.0·IQR: [{cerco_inf_3_0:.4f}, {cerco_sup_3_0:.4f}]"
    )
    print(
        f"  Outliers moderados: {n_moderados:,} ({pct_moderados:.2f}%) | "
        f"Extremos: {n_extremos:,} ({pct_extremos:.2f}%) | "
        f"Total (>1.5·IQR): {n_tot_out:,} ({pct_tot_out:.2f}%)"
    )
    ret_out_txt = f"{ret_en_outliers:.2f}%" if not np.isnan(ret_en_outliers) else "N/A"
    ret_in_txt = f"{ret_no_outliers:.2f}%" if not np.isnan(ret_no_outliers) else "N/A"
    print(
        f"  Tasa de retención -> Dentro de outliers: {ret_out_txt} | "
        f"Fuera de outliers: {ret_in_txt}\n"
    )

    # ---------------------------------------------------------------------
    # Diagrama de caja horizontal individual con estilo institucional UNITEC
    # ---------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.boxplot(
        serie.to_numpy(dtype=float),
        orientation="horizontal",
        widths=0.45,
        patch_artist=True,
        boxprops=dict(facecolor=AZUL, edgecolor=AZUL, linewidth=2),
        whiskerprops=dict(color=AZUL, linewidth=2),
        capprops=dict(color=AZUL, linewidth=2),
        medianprops=dict(color="white", linewidth=3),
        flierprops=dict(
            marker="o",
            markerfacecolor=AZUL,
            markeredgecolor=AZUL,
            markersize=5,
            alpha=0.5,
        ),
    )

    ax.set_yticks([1])
    ax.set_yticklabels([var])
    ax.set_xlabel(var)
    ax.set_title(
        f"Diagrama de caja de Tukey: {var} (outliers = {n_tot_out:,}; {pct_tot_out:.2f}%)",
        pad=15,
    )

    ruta_fig = ruta_figuras / f"03_box_{var}.png"
    fig.savefig(ruta_fig)
    plt.close(fig)

# =========================================================================
# 3. Exportación de resultados a CSV (UTF-8 con BOM para Excel)
# =========================================================================
df_outliers = pd.DataFrame(filas_resultados)
ruta_csv = ruta_reportes / "03_outliers_tukey.csv"
df_outliers.to_csv(ruta_csv, index=False, encoding="utf-8-sig")

print("=" * 94)
print(f"Tabla exportada a: {ruta_csv}")
print(f"Diagramas de caja guardados en: {ruta_figuras}")
print("=" * 94)
