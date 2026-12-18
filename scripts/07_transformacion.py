"""Fase IV (Paso 2): Partición estratificada, transformación sin fuga y auditoría de escalas (AN74202)."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
import matplotlib.pyplot as plt

# Asegurar importación de módulos locales desde scripts/
RUTA_SCRIPTS = Path(__file__).resolve().parent
if str(RUTA_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(RUTA_SCRIPTS))

from estilo_unitec import aplicar_estilo, AZUL
from preprocesador import (
    SEMILLA,
    VARS_NUMERICAS,
    VARS_NOMINALES,
    VARIABLE_OBJETIVO,
    construir_preprocesador,
)

# Aplicar estilo gráfico institucional UNITEC (18 pt negrita, sin cuadrícula, 300 DPI)
aplicar_estilo()

# =========================================================================
# 1. Configuración de rutas y lectura de la matriz saneada
# =========================================================================
RAIZ_PROYECTO = RUTA_SCRIPTS.parent
RUTA_MATRIZ = RAIZ_PROYECTO / "datos" / "matriz_modelado.parquet"
RUTA_REPORTES = RAIZ_PROYECTO / "reportes"
RUTA_FIGURAS = RUTA_REPORTES / "figuras" / "avance2"

RUTA_REPORTES.mkdir(parents=True, exist_ok=True)
RUTA_FIGURAS.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(RUTA_MATRIZ)
X = df.drop(columns=[VARIABLE_OBJETIVO])
y = df[VARIABLE_OBJETIVO]

# =========================================================================
# 2. Partición estratificada 80/20 ANTES de cualquier ajuste aprendido
# =========================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=SEMILLA,
)

n_total = len(df)
n_train = len(X_train)
n_test = len(X_test)
tasa_fuga_total = float(y.mean() * 100.0)
tasa_fuga_train = float(y_train.mean() * 100.0)
tasa_fuga_test = float(y_test.mean() * 100.0)

print("=" * 86)
print("FASE IV - TRANSFORMACIÓN, ESCALAMIENTO Y AUDITORÍA SIN FUGA (AN74202)")
print("=" * 86)
print("Partición estratificada (80% entrenamiento / 20% prueba, random_state=42):")
print(f"  - Total:         {n_total:,} filas | tasa de fuga = {tasa_fuga_total:.4f}% ({int(y.sum()):,} casos)")
print(f"  - Entrenamiento: {n_train:,} filas | tasa de fuga = {tasa_fuga_train:.4f}% ({int(y_train.sum()):,} casos)")
print(f"  - Prueba:        {n_test:,} filas | tasa de fuga = {tasa_fuga_test:.4f}% ({int(y_test.sum()):,} casos)")

# =========================================================================
# 3. Ajuste exclusivo en entrenamiento y transformación en prueba
# =========================================================================
preprocesador = construir_preprocesador(random_state=SEMILLA)
X_train_proc = preprocesador.fit_transform(X_train)
X_test_proc = preprocesador.transform(X_test)

nombres_columnas = preprocesador.get_feature_names_out().tolist()
df_train_proc = pd.DataFrame(X_train_proc, columns=nombres_columnas, index=X_train.index)
df_test_proc = pd.DataFrame(X_test_proc, columns=nombres_columnas, index=X_test.index)

print(f"\nPreprocesamiento ajustado solo con entrenamiento ({len(nombres_columnas)} columnas resultantes):")
print(f"  - Shape entrenamiento transformado: {df_train_proc.shape}")
print(f"  - Shape prueba transformado:        {df_test_proc.shape}")
print("  - Columnas resultantes:")
for idx, nombre_col in enumerate(nombres_columnas, start=1):
    print(f"      {idx:2d}. {nombre_col}")

# =========================================================================
# 4. Auditoría antes/después en entrenamiento (4 variables numéricas)
# =========================================================================
varianzas_antes = {}
varianzas_despues = {}
stats_antes = {}
stats_despues = {}

for col in VARS_NUMERICAS:
    s_antes = X_train[col].dropna().astype("float64")
    s_despues = df_train_proc[col].astype("float64")

    var_a = float(s_antes.var(ddof=1))
    var_d = float(s_despues.var(ddof=1))
    varianzas_antes[col] = var_a
    varianzas_despues[col] = var_d

    stats_antes[col] = {
        "n": int(len(s_antes)),
        "media": float(s_antes.mean()),
        "desv": float(s_antes.std(ddof=1)),
        "varianza": var_a,
        "asimetria": float(stats.skew(s_antes, bias=False)),
    }
    stats_despues[col] = {
        "n": int(len(s_despues)),
        "media": float(s_despues.mean()),
        "desv": float(s_despues.std(ddof=1)),
        "varianza": var_d,
        "asimetria": float(stats.skew(s_despues, bias=False)),
    }

varianza_total_antes = sum(varianzas_antes.values())
varianza_total_despues = sum(varianzas_despues.values())

filas_auditoria = []
for col in VARS_NUMERICAS:
    aporte_antes_pct = (varianzas_antes[col] / varianza_total_antes) * 100.0
    aporte_despues_pct = (varianzas_despues[col] / varianza_total_despues) * 100.0

    filas_auditoria.append(
        {
            "variable": col,
            "n_antes": stats_antes[col]["n"],
            "media_antes": round(stats_antes[col]["media"], 6),
            "desv_antes": round(stats_antes[col]["desv"], 6),
            "varianza_antes": round(stats_antes[col]["varianza"], 6),
            "asimetria_antes": round(stats_antes[col]["asimetria"], 6),
            "aporte_varianza_antes_pct": round(aporte_antes_pct, 4),
            "n_despues": stats_despues[col]["n"],
            "media_despues": round(stats_despues[col]["media"], 6),
            "desv_despues": round(stats_despues[col]["desv"], 6),
            "varianza_despues": round(stats_despues[col]["varianza"], 6),
            "asimetria_despues": round(stats_despues[col]["asimetria"], 6),
            "aporte_varianza_despues_pct": round(aporte_despues_pct, 4),
        }
    )

df_auditoria = pd.DataFrame(filas_auditoria)
ruta_auditoria_csv = RUTA_REPORTES / "07_auditoria_escalas.csv"
df_auditoria.to_csv(ruta_auditoria_csv, index=False, encoding="utf-8-sig")

print("\nAuditoría antes vs después en entrenamiento (4 numéricas):")
for fila in filas_auditoria:
    print(
        f"  - {fila['variable']}:\n"
        f"      Antes   -> media={fila['media_antes']:.4f}, DE={fila['desv_antes']:.4f}, "
        f"asimetría={fila['asimetria_antes']:.4f}, aporte var={fila['aporte_varianza_antes_pct']:.2f}%\n"
        f"      Después -> media={fila['media_despues']:.4f}, DE={fila['desv_despues']:.4f}, "
        f"asimetría={fila['asimetria_despues']:.4f}, aporte var={fila['aporte_varianza_despues_pct']:.2f}%"
    )

# =========================================================================
# 5. Verificación de la trampa de la variable ficticia (rango matricial)
# =========================================================================
intercepto = np.ones((n_train, 1), dtype=float)

# Caso 1: One-Hot completo (drop=None) + intercepto
ohe_completo = OneHotEncoder(drop=None, sparse_output=False)
M_completo = ohe_completo.fit_transform(X_train[VARS_NOMINALES])
cols_completo = ["intercepto"] + ohe_completo.get_feature_names_out(VARS_NOMINALES).tolist()
X_diseno_completo = np.hstack([intercepto, M_completo])
rango_completo = int(np.linalg.matrix_rank(X_diseno_completo))

# Caso 2: One-Hot con drop="first" + intercepto
ohe_drop = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
M_drop = ohe_drop.fit_transform(X_train[VARS_NOMINALES])
cols_drop = ["intercepto"] + ohe_drop.get_feature_names_out(VARS_NOMINALES).tolist()
X_diseno_drop = np.hstack([intercepto, M_drop])
rango_drop = int(np.linalg.matrix_rank(X_diseno_drop))

filas_trampa = [
    {
        "especificacion": "Intercepto + One-Hot completo (drop=None)",
        "n_filas": n_train,
        "n_columnas": int(X_diseno_completo.shape[1]),
        "rango_matricial": rango_completo,
        "deficit_rango": int(X_diseno_completo.shape[1] - rango_completo),
        "rango_completo": rango_completo == X_diseno_completo.shape[1],
        "columnas": " | ".join(cols_completo),
    },
    {
        "especificacion": "Intercepto + One-Hot drop='first'",
        "n_filas": n_train,
        "n_columnas": int(X_diseno_drop.shape[1]),
        "rango_matricial": rango_drop,
        "deficit_rango": int(X_diseno_drop.shape[1] - rango_drop),
        "rango_completo": rango_drop == X_diseno_drop.shape[1],
        "columnas": " | ".join(cols_drop),
    },
]

df_trampa = pd.DataFrame(filas_trampa)
ruta_trampa_csv = RUTA_REPORTES / "07_trampa_ficticia.csv"
df_trampa.to_csv(ruta_trampa_csv, index=False, encoding="utf-8-sig")

print("\nVerificación de la trampa de la variable ficticia (numpy.linalg.matrix_rank):")
for fila in filas_trampa:
    print(
        f"  - {fila['especificacion']}: "
        f"columnas={fila['n_columnas']}, rango={fila['rango_matricial']}, "
        f"déficit={fila['deficit_rango']} (rango completo={fila['rango_completo']})"
    )
    print(f"      Columnas: {fila['columnas']}")

# =========================================================================
# 6. Figuras en reportes/figuras/avance2/ (estilo institucional UNITEC)
# =========================================================================
# Figura A: Barras agrupadas de aporte a la varianza total (%) antes/después
fig_var, ax_var = plt.subplots(figsize=(14, 8))
etiquetas_vars = df_auditoria["variable"].tolist()
aportes_antes = df_auditoria["aporte_varianza_antes_pct"].to_numpy()
aportes_despues = df_auditoria["aporte_varianza_despues_pct"].to_numpy()

posiciones = np.arange(len(etiquetas_vars))
ancho = 0.36

barras_antes = ax_var.bar(
    posiciones - ancho / 2,
    aportes_antes,
    width=ancho,
    color="#8A9BA8",
    edgecolor=AZUL,
    linewidth=1.5,
    label="Antes (escala cruda)",
)
barras_despues = ax_var.bar(
    posiciones + ancho / 2,
    aportes_despues,
    width=ancho,
    color=AZUL,
    edgecolor=AZUL,
    linewidth=1.5,
    label="Después (transformado + StandardScaler)",
)

ax_var.bar_label(barras_antes, fmt="%.1f%%", padding=5)
ax_var.bar_label(barras_despues, fmt="%.1f%%", padding=5)

ax_var.set_xticks(posiciones)
ax_var.set_xticklabels(etiquetas_vars)
ax_var.set_ylabel("Aporte a la varianza total (%)")
ax_var.set_xlabel("Variables numéricas (conjunto de entrenamiento)")
ax_var.set_title("Aporte a la varianza total: antes vs después del escalamiento", pad=20)
ax_var.set_ylim(0, max(float(aportes_antes.max()), float(aportes_despues.max())) * 1.18)
ax_var.legend(frameon=True, facecolor="white", edgecolor=AZUL, loc="upper left")

plt.tight_layout()
ruta_fig_var = RUTA_FIGURAS / "07_aporte_varianza.png"
fig_var.savefig(ruta_fig_var)
plt.close(fig_var)

# Figuras B: Histogramas antes vs después para cada una de las 4 numéricas
rutas_hist = []
for col in VARS_NUMERICAS:
    s_antes = X_train[col].dropna().astype("float64")
    s_despues = df_train_proc[col].astype("float64")
    asim_a = stats_antes[col]["asimetria"]
    asim_d = stats_despues[col]["asimetria"]

    fig_h, axes = plt.subplots(1, 2, figsize=(16, 7))

    axes[0].hist(
        s_antes,
        bins=40,
        density=True,
        color="#8A9BA8",
        edgecolor="white",
        alpha=0.95,
    )
    axes[0].set_title(f"Antes: {col}\n(asimetría = {asim_a:.2f})", pad=14)
    axes[0].set_xlabel(f"{col} (original)")
    axes[0].set_ylabel("Densidad")

    axes[1].hist(
        s_despues,
        bins=40,
        density=True,
        color=AZUL,
        edgecolor="white",
        alpha=0.95,
    )
    axes[1].set_title(f"Después: {col}\n(asimetría = {asim_d:.2f})", pad=14)
    axes[1].set_xlabel(f"{col} (transformado)")
    axes[1].set_ylabel("Densidad")

    plt.tight_layout()
    ruta_h = RUTA_FIGURAS / f"07_hist_antes_despues_{col}.png"
    fig_h.savefig(ruta_h)
    plt.close(fig_h)
    rutas_hist.append(ruta_h)

print("\nExportaciones generadas:")
print(f"  - Auditoría de escalas:   {ruta_auditoria_csv}")
print(f"  - Trampa variable ficticia:{ruta_trampa_csv}")
print(f"  - Figura aporte varianza: {ruta_fig_var}")
for ruta_h in rutas_hist:
    print(f"  - Histograma antes/desp.: {ruta_h}")
print("=" * 86)
