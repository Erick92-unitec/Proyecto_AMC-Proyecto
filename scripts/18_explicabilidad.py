"""Fase VI · Explicabilidad del modelo campeón congelado, tasas por tramo, hipótesis y auditoría de fuga."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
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
from supuestos_economicos import TASA_BASE

# Aplicar estilo institucional UNITEC (18 pt negrita, sin cuadrícula, 300 DPI)
aplicar_estilo()

# =============================================================================
# 1. Rutas, carga del modelo congelado y matriz de modelado (sin reentrenar)
# =============================================================================
RUTA_MATRIZ = RAIZ_PROYECTO / "datos" / "matriz_modelado.parquet"
RUTA_REPORTES = RAIZ_PROYECTO / "reportes"
RUTA_FIGURAS = RUTA_REPORTES / "figuras" / "avance3"
RUTA_REPORTES.mkdir(parents=True, exist_ok=True)
RUTA_FIGURAS.mkdir(parents=True, exist_ok=True)

modelo_congelado, _ = cargar_modelo_congelado()
metadatos = getattr(modelo_congelado, "metadatos_", {})
variables_entrada = metadatos["variables_entrada"]

df_matriz = pd.read_parquet(RUTA_MATRIZ)
X = df_matriz[variables_entrada]
y = df_matriz["churn"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42,
)

print("=" * 88)
print("FASE VI · EXPLICABILIDAD, TASAS POR TRAMO, HIPÓTESIS Y AUDITORÍA DE FUGA")
print("=" * 88)
print(f"Matriz completa: {len(df_matriz):,} clientes | Prueba: {len(X_test):,} clientes")

# =============================================================================
# 2. Importancia por permutación en prueba (scoring="roc_auc", n_repeats=10)
# =============================================================================
perm = permutation_importance(
    modelo_congelado,
    X_test,
    y_test,
    scoring="roc_auc",
    n_repeats=10,
    random_state=42,
    n_jobs=-1,
)

orden_imp = np.argsort(-perm.importances_mean)
filas_imp = []
for puesto, idx in enumerate(orden_imp, start=1):
    filas_imp.append(
        {
            "puesto": puesto,
            "variable": variables_entrada[idx],
            "caida_auc_media": round(float(perm.importances_mean[idx]), 6),
            "caida_auc_std": round(float(perm.importances_std[idx]), 6),
        }
    )

df_imp = pd.DataFrame(filas_imp)
ruta_imp_csv = RUTA_REPORTES / "18_importancia.csv"
df_imp.to_csv(ruta_imp_csv, index=False, encoding="utf-8-sig")

print("\n1. Importancia por permutación en prueba (caída de AUC-ROC, 10 repeticiones):")
print(df_imp.to_string(index=False))

# Figura 1: 18_importancia_permutacion.png (barras horizontales azules, top 3 en cyan)
df_imp_plot = df_imp.iloc[::-1].reset_index(drop=True)  # de menor a mayor para barh ascendente
fig_imp, ax_imp = plt.subplots(figsize=(14, 9))
pos_y = np.arange(len(df_imp_plot))
barras_imp = ax_imp.barh(
    pos_y,
    df_imp_plot["caida_auc_media"],
    xerr=df_imp_plot["caida_auc_std"],
    color=AZUL,
    edgecolor=AZUL,
    error_kw=dict(ecolor=AZUL, elinewidth=2.0, capsize=4),
    height=0.68,
)

# Las 3 primeras en importancia quedan arriba (últimos 3 índices de df_imp_plot)
indices_top3 = list(range(len(df_imp_plot) - 3, len(df_imp_plot)))
resaltar(barras_imp, indices_top3)

# Etiquetas de datos en #002D72 ubicadas a la derecha de la barra de error
desplazamiento = max(df_imp_plot["caida_auc_media"].max() * 0.02, 0.003)
for i, fila_i in df_imp_plot.iterrows():
    val_x = float(fila_i["caida_auc_media"]) + float(fila_i["caida_auc_std"]) + desplazamiento
    ax_imp.text(
        val_x,
        i,
        f"{fila_i['caida_auc_media']:.4f} ± {fila_i['caida_auc_std']:.4f}",
        va="center",
        ha="left",
        color=AZUL,
        fontsize=15,
        fontweight="bold",
    )

ax_imp.set_yticks(pos_y, df_imp_plot["variable"])
ax_imp.set_xlabel("Caída media del AUC-ROC al permutar la variable")
ax_imp.set_title("Importancia por permutación en prueba (top 3 resaltadas)", pad=18)
max_x = float((df_imp_plot["caida_auc_media"] + df_imp_plot["caida_auc_std"]).max())
ax_imp.set_xlim(min(-0.005, float(df_imp_plot["caida_auc_media"].min()) - 0.005), max_x * 1.32)

plt.tight_layout()
ruta_fig_imp = RUTA_FIGURAS / "18_importancia_permutacion.png"
fig_imp.savefig(ruta_fig_imp, dpi=300)
plt.close(fig_imp)

# =============================================================================
# 3. Dependencia parcial de las 4 variables más importantes (probabilidad calibrada)
# =============================================================================
top4_vars = df_imp["variable"].iloc[:4].tolist()
# Convertir columnas enteras a float64 en una copia para evitar rechazo de partial_dependence en sklearn
X_test_pdp = X_test.copy()
for col_int in X_test_pdp.select_dtypes(include=["integer"]).columns:
    X_test_pdp[col_int] = X_test_pdp[col_int].astype("float64")

fig_pdp, ejes_pdp = plt.subplots(2, 2, figsize=(16, 12))
ejes_pdp_flat = ejes_pdp.ravel()

for ax_p, var_nombre in zip(ejes_pdp_flat, top4_vars):
    es_discreta = X_test_pdp[var_nombre].nunique() <= 2 or X_test_pdp[var_nombre].dtype == object
    res_pdp = partial_dependence(
        modelo_congelado,
        X_test_pdp,
        features=[var_nombre],
        categorical_features=[var_nombre] if es_discreta else None,
        kind="average",
        grid_resolution=40,
    )
    valores_grid = np.asarray(res_pdp["grid_values"][0])
    prob_media_pct = np.asarray(res_pdp["average"][0]) * 100.0

    ax_p.axhline(
        TASA_BASE * 100.0,
        color=AZUL,
        linestyle=":",
        linewidth=2.0,
        label=f"Tasa base ({TASA_BASE * 100:.2f}%)",
    )

    if len(valores_grid) <= 2:
        etiquetas_bin = [f"{int(v)}" for v in valores_grid]
        barras_bin = ax_p.bar(
            etiquetas_bin,
            prob_media_pct,
            color=AZUL,
            width=0.45,
        )
        idx_mayor = int(np.argmax(prob_media_pct))
        et_bin = ax_p.bar_label(barras_bin, fmt="%.1f%%", padding=5, fontsize=16, fontweight="bold")
        resaltar(barras_bin, [idx_mayor], et_bin)
        ax_p.set_ylim(0, max(prob_media_pct.max(), TASA_BASE * 100.0) * 1.28)
    else:
        ax_p.plot(valores_grid, prob_media_pct, color=AZUL, linewidth=3.2)
        idx_max_pdp = int(np.argmax(prob_media_pct))
        ax_p.scatter(
            [valores_grid[idx_max_pdp]],
            [prob_media_pct[idx_max_pdp]],
            color=CIAN,
            edgecolor=AZUL,
            linewidth=2.0,
            s=110,
            zorder=5,
        )
        ax_p.set_ylim(
            max(0.0, min(prob_media_pct.min(), TASA_BASE * 100.0) - 3.0),
            max(prob_media_pct.max(), TASA_BASE * 100.0) + 4.0,
        )

    ax_p.set_xlabel(var_nombre)
    ax_p.set_ylabel("Probabilidad calibrada (%)")
    ax_p.set_title(f"Dependencia parcial: {var_nombre}", pad=12)
    ax_p.legend(frameon=False, fontsize=14, loc="best")

plt.tight_layout()
ruta_fig_pdp = RUTA_FIGURAS / "18_dependencia_parcial.png"
fig_pdp.savefig(ruta_fig_pdp, dpi=300)
plt.close(fig_pdp)

# =============================================================================
# 4. Tasa de fuga observada por tramo con intervalo de confianza 95 % de Wilson
# =============================================================================
Z_95 = float(norm.ppf(0.975))


def wilson_ic95(exitos: int, n_total: int) -> tuple[float, float]:
    """Calcula el intervalo de confianza del 95 % de Wilson para una proporción."""
    if n_total == 0:
        return 0.0, 0.0
    p = exitos / n_total
    z2 = Z_95 ** 2
    denom = 1.0 + z2 / n_total
    centro = (p + z2 / (2.0 * n_total)) / denom
    margen = (Z_95 / denom) * np.sqrt((p * (1.0 - p)) / n_total + z2 / (4.0 * n_total ** 2))
    return max(0.0, float(centro - margen)), min(1.0, float(centro + margen))


def resumir_segmentos(df_datos: pd.DataFrame, col_grupo: pd.Series, variable_nombre: str) -> list[dict]:
    """Resume conteos, tasa de fuga, IC 95 % de Wilson y diferencia vs tasa base por tramo."""
    filas_seg = []
    grupos = df_datos.groupby(col_grupo, observed=False)
    for tramo, sub in grupos:
        n_cli = int(len(sub))
        fugas = int(sub["churn"].sum())
        tasa = fugas / n_cli if n_cli > 0 else 0.0
        ic_inf, ic_sup = wilson_ic95(fugas, n_cli)
        filas_seg.append(
            {
                "variable": variable_nombre,
                "tramo": str(tramo),
                "n_clientes": n_cli,
                "fugas": fugas,
                "tasa_fuga": round(tasa, 6),
                "tasa_fuga_pct": round(tasa * 100.0, 2),
                "wilson_ic95_inf": round(ic_inf, 6),
                "wilson_ic95_sup": round(ic_sup, 6),
                "wilson_ic95_inf_pct": round(ic_inf * 100.0, 2),
                "wilson_ic95_sup_pct": round(ic_sup * 100.0, 2),
                "dif_vs_tasa_base_pp": round((tasa - TASA_BASE) * 100.0, 2),
            }
        )
    return filas_seg


filas_tramos = []
for var_quintil in ("antiguedad_dias", "avgordersize"):
    cortes = pd.qcut(df_matriz[var_quintil], q=5, duplicates="drop")
    etiquetas_q = [
        f"Q{k + 1} ({max(0.0, iv.left):.0f}–{iv.right:.0f})"
        for k, iv in enumerate(cortes.cat.categories)
    ]
    cortes_nom = cortes.cat.rename_categories(etiquetas_q)
    filas_tramos.extend(resumir_segmentos(df_matriz, cortes_nom, var_quintil))

serie_freq = pd.Categorical(
    np.where(df_matriz["orderfrequency"] == 0, "= 0", "> 0"),
    categories=["= 0", "> 0"],
    ordered=True,
)
filas_tramos.extend(resumir_segmentos(df_matriz, serie_freq, "orderfrequency"))

serie_demora = pd.Categorical(
    np.where(df_matriz["dias_a_1a_compra"] == 0, "= 0", "> 0"),
    categories=["= 0", "> 0"],
    ordered=True,
)
filas_tramos.extend(resumir_segmentos(df_matriz, serie_demora, "dias_a_1a_compra"))

for var_bin in ("paperlesscommunication", "automaticrefill", "doorstepdelivery"):
    serie_bin = pd.Categorical(
        df_matriz[var_bin].astype(int).astype(str),
        categories=["0", "1"],
        ordered=True,
    )
    filas_tramos.extend(resumir_segmentos(df_matriz, serie_bin, var_bin))

df_tramos = pd.DataFrame(filas_tramos)
ruta_tramos_csv = RUTA_REPORTES / "18_fuga_por_tramo.csv"
df_tramos.to_csv(ruta_tramos_csv, index=False, encoding="utf-8-sig")

print("\n2. Tasa de fuga observada por tramo (IC 95 % de Wilson):")
print(
    df_tramos[
        ["variable", "tramo", "n_clientes", "tasa_fuga_pct", "wilson_ic95_inf_pct", "wilson_ic95_sup_pct"]
    ].to_string(index=False)
)

# Figura 3: 18_fuga_por_tramo.png (paneles por variable con tasa base en línea punteada)
orden_vars_fig = [
    ("antiguedad_dias", "Cohorte de registro (antiguedad_dias)"),
    ("avgordersize", "Ticket promedio (avgordersize)"),
    ("paperlesscommunication", "Comunicación sin papel (paperless)"),
    ("orderfrequency", "Frecuencia de compra (orderfrequency)"),
    ("dias_a_1a_compra", "Demora a 1.ª compra (dias_a_1a_compra)"),
    ("automaticrefill", "Reabastecimiento automático (automaticrefill)"),
    ("doorstepdelivery", "Entrega a domicilio (doorstepdelivery)"),
]

fig_tr, ejes_tr = plt.subplots(4, 2, figsize=(20, 22))
ejes_tr_flat = ejes_tr.ravel()

for ax_t, (var_k, titulo_v) in zip(ejes_tr_flat, orden_vars_fig):
    sub_v = df_tramos[df_tramos["variable"] == var_k].reset_index(drop=True)
    x_pos = np.arange(len(sub_v))
    tasas_pct = sub_v["tasa_fuga_pct"].to_numpy()
    err_inf = tasas_pct - sub_v["wilson_ic95_inf_pct"].to_numpy()
    err_sup = sub_v["wilson_ic95_sup_pct"].to_numpy() - tasas_pct

    barras_t = ax_t.bar(
        x_pos,
        tasas_pct,
        yerr=[err_inf, err_sup],
        color=AZUL,
        edgecolor=AZUL,
        error_kw=dict(ecolor=AZUL, elinewidth=2.0, capsize=4),
        width=0.58,
    )
    et_t = ax_t.bar_label(barras_t, fmt="%.1f%%", padding=6, fontsize=15, fontweight="bold")
    idx_pico = int(np.argmax(tasas_pct))
    resaltar(barras_t, [idx_pico], et_t)

    ax_t.axhline(
        TASA_BASE * 100.0,
        color=AZUL,
        linestyle=":",
        linewidth=2.4,
        label=f"Tasa base ({TASA_BASE * 100:.2f}%)",
    )

    etiquetas_x = [t.split(" ")[0] if t.startswith("Q") else t for t in sub_v["tramo"]]
    ax_t.set_xticks(x_pos, etiquetas_x)
    ax_t.set_ylabel("Tasa de fuga (%)")
    ax_t.set_title(titulo_v, pad=12)
    ax_t.set_ylim(0, max(sub_v["wilson_ic95_sup_pct"].max(), TASA_BASE * 100.0) * 1.28)
    ax_t.legend(frameon=False, fontsize=14, loc="upper right")

# Ocultar el octavo panel vacío con nota de lectura
ax_vacio = ejes_tr_flat[-1]
ax_vacio.axis("off")
ax_vacio.text(
    0.05,
    0.55,
    (
        "Lectura de tramos (n = 29,804):\n"
        f"• Línea punteada: tasa base {TASA_BASE * 100:.2f}%\n"
        "• Barras en cyan: tramo de mayor fuga por variable\n"
        "• Bigotes: intervalo de confianza 95 % de Wilson"
    ),
    color=AZUL,
    fontsize=18,
    fontweight="bold",
    va="center",
)

plt.tight_layout()
ruta_fig_tr = RUTA_FIGURAS / "18_fuga_por_tramo.png"
fig_tr.savefig(ruta_fig_tr, dpi=300)
plt.close(fig_tr)

# =============================================================================
# 5. Tabla de hipótesis del Avance 1 (evidencia punto 3 + importancia punto 1)
# =============================================================================
mapa_imp = df_imp.set_index("variable").to_dict(orient="index")


def texto_tramo(var_name: str, idx_row: int) -> str:
    sub = df_tramos[df_tramos["variable"] == var_name].reset_index(drop=True)
    r = sub.iloc[idx_row]
    return (
        f"{r['tramo']}: {r['tasa_fuga_pct']:.2f}% "
        f"(IC95%: {r['wilson_ic95_inf_pct']:.2f}%–{r['wilson_ic95_sup_pct']:.2f}%, n={r['n_clientes']:,})"
    )


def texto_imp(var_name: str) -> str:
    info = mapa_imp[var_name]
    return f"{var_name}: caída AUC = {info['caida_auc_media']:.4f} ± {info['caida_auc_std']:.4f} (puesto {info['puesto']})"


hipotesis_filas = [
    {
        "hipotesis_avance1": "H1 · Adopción digital (paperlesscommunication)",
        "variables_evaluadas": "paperlesscommunication",
        "evidencia_punto3": (
            f"{texto_tramo('paperlesscommunication', 0)} frente a {texto_tramo('paperlesscommunication', 1)} "
            f"(diferencia de {df_tramos[df_tramos['variable']=='paperlesscommunication']['tasa_fuga_pct'].iloc[0] - df_tramos[df_tramos['variable']=='paperlesscommunication']['tasa_fuga_pct'].iloc[1]:+.2f} pp)"
        ),
        "importancia_punto1": texto_imp("paperlesscommunication"),
        "veredicto": "confirmada",
    },
    {
        "hipotesis_avance1": "H2 · Conducta de recompra (orderfrequency)",
        "variables_evaluadas": "orderfrequency",
        "evidencia_punto3": (
            f"{texto_tramo('orderfrequency', 0)} frente a {texto_tramo('orderfrequency', 1)} "
            f"(diferencia de {df_tramos[df_tramos['variable']=='orderfrequency']['tasa_fuga_pct'].iloc[0] - df_tramos[df_tramos['variable']=='orderfrequency']['tasa_fuga_pct'].iloc[1]:+.2f} pp)"
        ),
        "importancia_punto1": texto_imp("orderfrequency"),
        "veredicto": "parcial",
    },
    {
        "hipotesis_avance1": "H3 · Demora en activarse (dias_a_1a_compra)",
        "variables_evaluadas": "dias_a_1a_compra",
        "evidencia_punto3": (
            f"{texto_tramo('dias_a_1a_compra', 0)} frente a {texto_tramo('dias_a_1a_compra', 1)} "
            f"(diferencia de {df_tramos[df_tramos['variable']=='dias_a_1a_compra']['tasa_fuga_pct'].iloc[1] - df_tramos[df_tramos['variable']=='dias_a_1a_compra']['tasa_fuga_pct'].iloc[0]:+.2f} pp al demorarse)"
        ),
        "importancia_punto1": texto_imp("dias_a_1a_compra"),
        "veredicto": "parcial",
    },
    {
        "hipotesis_avance1": "H4 · Ticket promedio (avgordersize)",
        "variables_evaluadas": "avgordersize",
        "evidencia_punto3": (
            f"{texto_tramo('avgordersize', 0)}; pico en {texto_tramo('avgordersize', 2)}; "
            f"extremo alto {texto_tramo('avgordersize', 4)} (sin gradiente monótono)"
        ),
        "importancia_punto1": texto_imp("avgordersize"),
        "veredicto": "refutada",
    },
    {
        "hipotesis_avance1": "H5 · Servicios de conveniencia (automaticrefill y doorstepdelivery)",
        "variables_evaluadas": "automaticrefill, doorstepdelivery",
        "evidencia_punto3": (
            f"automaticrefill {texto_tramo('automaticrefill', 0)} vs {texto_tramo('automaticrefill', 1)}; "
            f"doorstepdelivery {texto_tramo('doorstepdelivery', 0)} vs {texto_tramo('doorstepdelivery', 1)}"
        ),
        "importancia_punto1": f"{texto_imp('automaticrefill')} | {texto_imp('doorstepdelivery')}",
        "veredicto": "confirmada",
    },
    {
        "hipotesis_avance1": "H6 · Cohorte de registro (antiguedad_dias)",
        "variables_evaluadas": "antiguedad_dias",
        "evidencia_punto3": (
            f"Mínimo en {texto_tramo('antiguedad_dias', 1)} frente a máximo en {texto_tramo('antiguedad_dias', 4)}"
        ),
        "importancia_punto1": texto_imp("antiguedad_dias"),
        "veredicto": "confirmada",
    },
]

df_hipotesis = pd.DataFrame(hipotesis_filas)
ruta_hip_csv = RUTA_REPORTES / "18_hipotesis.csv"
df_hipotesis.to_csv(ruta_hip_csv, index=False, encoding="utf-8-sig")

print("\n3. Tabla de hipótesis del Avance 1:")
print(df_hipotesis[["hipotesis_avance1", "veredicto"]].to_string(index=False))

# =============================================================================
# 6. Tabla de auditoría de fuga (lectura de reportes Avance 2, sin reentrenar)
# =============================================================================
df_torneo_av2 = pd.read_csv(RUTA_REPORTES / "08_torneo_cv.csv", encoding="utf-8-sig")
df_perm_av2 = pd.read_csv(RUTA_REPORTES / "09_etiquetas_permutadas.csv", encoding="utf-8-sig")
df_fuga_av2 = pd.read_csv(RUTA_REPORTES / "09_contraste_fuga.csv", encoding="utf-8-sig")
df_trib_av2 = pd.read_csv(RUTA_REPORTES / "10_tribunal_metricas.csv", encoding="utf-8-sig")

fila_contam = df_fuga_av2[df_fuga_av2["escenario"].str.contains("CONTAMINADO", case=False)].iloc[0]
fila_cv_oficial = df_torneo_av2[df_torneo_av2["modelo"].str.contains("HistGradient", case=False)].iloc[0]
fila_trib_oficial = df_trib_av2[df_trib_av2["modelo"].str.contains("HistGradient", case=False)].iloc[0]
fila_perm_nulo = df_perm_av2[df_perm_av2["escenario"].str.contains("permutadas", case=False)].iloc[0]

# AUC-ROC en prueba del modelo calibrado congelado (solo predicción, sin reentrenar)
probs_test_cal = modelo_congelado.predict_proba(X_test)[:, 1]
auc_test_cal = float(roc_auc_score(y_test, probs_test_cal))
pr_auc_test_cal = float(average_precision_score(y_test, probs_test_cal))

filas_auditoria = [
    {
        "escenario": "Escenario contaminado (solo evidencia Avance 2)",
        "evaluacion": "Validación cruzada 5 pliegues (entrenamiento)",
        "variables_fuga": "numberofemails, emailopentate, emailclickrate (lastorder excluida desde Fase I por fuga temporal)",
        "roc_auc": round(float(fila_contam["roc_auc_val"]), 6),
        "roc_auc_std": round(float(fila_contam["roc_auc_val_std"]), 6),
        "pr_auc": round(float(fila_contam["pr_auc_val"]), 6),
        "fuente_reporte": "reportes/09_contraste_fuga.csv + reportes/01_diccionario_datos.csv",
        "Lectura para el directorio": (
            "Espejismo de desempeño: el AUC de 0.988 proviene de variables que registran actividad posterior o "
            "estructuralmente ligada a la renovación (correos enviados/abiertos/clics y lastorder). "
            "En producción no existen al momento de prevenir la fuga; usarlas generaría decisiones ciegas."
        ),
    },
    {
        "escenario": "Modelo oficial limpio (HistGradientBoosting)",
        "evaluacion": "Validación cruzada 5 pliegues (entrenamiento)",
        "variables_fuga": "Excluidas (9 variables limpias previas al corte)",
        "roc_auc": round(float(fila_cv_oficial["auc_validacion"]), 6),
        "roc_auc_std": round(float(fila_cv_oficial["auc_validacion_std"]), 6),
        "pr_auc": round(float(fila_cv_oficial["pr_auc_validacion"]), 6),
        "fuente_reporte": "reportes/08_torneo_cv.csv",
        "Lectura para el directorio": (
            "Capacidad predictiva genuina y estable (AUC 0.732 ± 0.004) sin depender de información futura. "
            "Establece el rango operativo esperado del modelo en datos nuevos."
        ),
    },
    {
        "escenario": "Modelo oficial sin calibrar (Tribunal Final)",
        "evaluacion": "Conjunto de prueba hold-out (n=5,961)",
        "variables_fuga": "Excluidas (9 variables limpias previas al corte)",
        "roc_auc": round(float(fila_trib_oficial["roc_auc"]), 6),
        "roc_auc_std": np.nan,
        "pr_auc": round(float(fila_trib_oficial["pr_auc"]), 6),
        "fuente_reporte": "reportes/10_tribunal_metricas.csv",
        "Lectura para el directorio": (
            "Confirma en clientes no vistos (AUC 0.738) que el modelo generaliza sin sobreajuste y mantiene "
            "su poder de ordenamiento de riesgo."
        ),
    },
    {
        "escenario": "Modelo oficial calibrado congelado (pipeline_campeon_v1)",
        "evaluacion": "Conjunto de prueba hold-out (n=5,961)",
        "variables_fuga": "Excluidas (9 variables limpias previas al corte)",
        "roc_auc": round(auc_test_cal, 6),
        "roc_auc_std": np.nan,
        "pr_auc": round(pr_auc_test_cal, 6),
        "fuente_reporte": "modelos/pipeline_campeon_v1.joblib (solo predicción)",
        "Lectura para el directorio": (
            "Mantiene la discriminación intacta (AUC 0.740) y alinea las probabilidades con la tasa real de fuga "
            "(20.55 %), habilitando decisiones financieras confiables con el umbral económico."
        ),
    },
    {
        "escenario": "Control nulo (etiquetas permutadas al azar)",
        "evaluacion": "Validación cruzada 5 pliegues (entrenamiento)",
        "variables_fuga": "Excluidas (etiqueta churn barajada aleatoriamente)",
        "roc_auc": round(float(fila_perm_nulo["roc_auc_val"]), 6),
        "roc_auc_std": round(float(fila_perm_nulo["roc_auc_val_std"]), 6),
        "pr_auc": round(float(fila_perm_nulo["pr_auc_val"]), 6),
        "fuente_reporte": "reportes/09_etiquetas_permutadas.csv",
        "Lectura para el directorio": (
            "Prueba negativa exitosa: al romper la relación real con la fuga, el AUC cae a 0.495 (puro azar). "
            "Demuestra que el 0.73–0.74 oficial no es ruido ni fuga oculta en el pipeline."
        ),
    },
]

df_auditoria = pd.DataFrame(filas_auditoria)
ruta_aud_csv = RUTA_REPORTES / "18_auditoria_fuga.csv"
df_auditoria.to_csv(ruta_aud_csv, index=False, encoding="utf-8-sig")

print("\n4. Auditoría de fuga (Avance 2 + modelo congelado):")
print(df_auditoria[["escenario", "roc_auc", "roc_auc_std", "pr_auc"]].to_string(index=False))

print("\nArchivos exportados:")
print(f"  - {ruta_imp_csv}")
print(f"  - {ruta_tramos_csv}")
print(f"  - {ruta_hip_csv}")
print(f"  - {ruta_aud_csv}")
print(f"  - {ruta_fig_imp}")
print(f"  - {ruta_fig_pdp}")
print(f"  - {ruta_fig_tr}")
print("=" * 88)
