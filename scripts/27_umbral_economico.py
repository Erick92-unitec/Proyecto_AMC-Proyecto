"""Fase VI · Búsqueda de umbral económico operable mediante probabilidades OOF (sin reentrenar el modelo campeón)."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

# Configurar salida UTF-8 en consola Windows
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# Asegurar importación de módulos locales en scripts/
RUTA_SCRIPTS = Path(__file__).resolve().parent
RAIZ_PROYECTO = RUTA_SCRIPTS.parent
if str(RUTA_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(RUTA_SCRIPTS))

from carga_modelo import cargar_modelo_congelado
from estilo_unitec import AZUL, CIAN, aplicar_estilo
from supuestos_economicos import OFERTA_FIJA, UMBRAL_CONGELADO

# Aplicar estilo gráfico institucional UNITEC (18 pt negrita, sin cuadrícula, 300 DPI)
aplicar_estilo()

# =============================================================================
# 1. Rutas y lectura de parámetros económicos y datos congelados
# =============================================================================
RUTA_MATRIZ = RAIZ_PROYECTO / "datos" / "matriz_modelado.parquet"
RUTA_INGRESO_RIESGO = RAIZ_PROYECTO / "reportes" / "15_ingreso_en_riesgo.csv"
RUTA_REPORTES = RAIZ_PROYECTO / "reportes"
RUTA_FIGURAS = RUTA_REPORTES / "figuras" / "avance3"
RUTA_REPORTES.mkdir(parents=True, exist_ok=True)
RUTA_FIGURAS.mkdir(parents=True, exist_ok=True)

# Leer costos unitarios de Falso Negativo del Avance 2 (reportes/15_ingreso_en_riesgo.csv)
# y costo unitario de Falso Positivo desde scripts/supuestos_economicos.py
df_ing = pd.read_csv(RUTA_INGRESO_RIESGO, encoding="utf-8-sig")
mapa_ing = df_ing.set_index("concepto")["valor"].to_dict()
costo_fn_conservador = float(mapa_ing["Costo de un Falso Negativo (conservador)"])
costo_fn_central = float(mapa_ing["Costo de un Falso Negativo (central)"])
costo_fp = float(OFERTA_FIJA)

# Cargar modelo congelado (solo lectura/predicción y verificación SHA-256)
modelo_congelado, _ = cargar_modelo_congelado()
metadatos = getattr(modelo_congelado, "metadatos_", {})
variables_entrada = metadatos["variables_entrada"]

# Cargar matriz de modelado (29,804 clientes) y repetir partición 80/20 estratificada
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
print("FASE VI · UMBRAL ECONÓMICO OPERABLE (OOF EN ENTRENAMIENTO + EVALUACIÓN EN PRUEBA)")
print("=" * 88)
print(f"Clientes totales: {len(df_matriz):,} | Train: {len(X_train):,} | Test: {len(X_test):,}")
print(
    f"Supuestos Avance 2 -> FN conservador: {costo_fn_conservador:.2f} u.m. | "
    f"FN central: {costo_fn_central:.2f} u.m. | FP: {costo_fp:.2f} u.m."
)

# =============================================================================
# 2. Probabilidades fuera de pliegue (OOF) en entrenamiento con clone(modelo)
# =============================================================================
# clone() crea copias sin ajustar para evaluación OOF; el .joblib congelado no se toca
cv_oof = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
probs_oof = cross_val_predict(
    clone(modelo_congelado),
    X_train,
    y_train,
    cv=cv_oof,
    method="predict_proba",
    n_jobs=-1,
)[:, 1]

# =============================================================================
# 3. Barrido de umbrales de 0.02 a 0.60 en pasos de 0.005 sobre OOF
# =============================================================================
umbrales_grid = np.round(np.arange(0.02, 0.60 + 1e-9, 0.005), 3)
y_train_arr = y_train.to_numpy()
filas_oof = []

for u in umbrales_grid:
    pred_oof = (probs_oof >= u).astype(int)
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_train_arr, pred_oof).ravel()]
    recall_oof = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision_oof = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    pct_alertado_oof = float(pred_oof.mean() * 100.0)
    costo_cons = float(fn * costo_fn_conservador + fp * costo_fp)
    costo_cent = float(fn * costo_fn_central + fp * costo_fp)

    filas_oof.append(
        {
            "umbral": float(u),
            "tn_oof": tn,
            "fp_oof": fp,
            "fn_oof": fn,
            "tp_oof": tp,
            "recall_oof": round(recall_oof, 6),
            "precision_oof": round(precision_oof, 6),
            "pct_alertado_oof": round(pct_alertado_oof, 4),
            "costo_total_conservador": round(costo_cons, 2),
            "costo_total_central": round(costo_cent, 2),
        }
    )

df_oof = pd.DataFrame(filas_oof)
ruta_curva_csv = RUTA_REPORTES / "27_curva_umbral_oof.csv"
df_oof.to_csv(ruta_curva_csv, index=False, encoding="utf-8-sig")

# =============================================================================
# 4. Selección de umbrales de costo mínimo puro y económico operable (Recall >= 0.80)
# =============================================================================
fila_min_cons = df_oof.loc[df_oof["costo_total_conservador"].idxmin()]
fila_min_cent = df_oof.loc[df_oof["costo_total_central"].idxmin()]

umbral_min_cons = float(fila_min_cons["umbral"])
umbral_min_cent = float(fila_min_cent["umbral"])

candidatos_rec80 = df_oof[df_oof["recall_oof"] >= 0.80]
if candidatos_rec80.empty:
    raise RuntimeError("Ningún umbral en la malla alcanzó Recall OOF >= 0.80.")

fila_econ = candidatos_rec80.loc[candidatos_rec80["umbral"].idxmax()]
umbral_economico = round(float(fila_econ["umbral"]), 3)

print("\nResultados en OOF (entrenamiento):")
print(
    f"  - Umbral de costo mínimo puro (conservador): {umbral_min_cons:.3f} | "
    f"Recall={fila_min_cons['recall_oof']:.4f} | Alertado={fila_min_cons['pct_alertado_oof']:.2f}% | "
    f"Costo={fila_min_cons['costo_total_conservador']:,.2f} u.m."
)
print(
    f"  - Umbral de costo mínimo puro (central):     {umbral_min_cent:.3f} | "
    f"Recall={fila_min_cent['recall_oof']:.4f} | Alertado={fila_min_cent['pct_alertado_oof']:.2f}% | "
    f"Costo={fila_min_cent['costo_total_central']:,.2f} u.m."
)
print(
    f"  - Umbral económico operable (máx. con Recall OOF >= 0.80): {umbral_economico:.3f} | "
    f"Recall={fila_econ['recall_oof']:.4f} | Precisión={fila_econ['precision_oof']:.4f} | "
    f"Alertado={fila_econ['pct_alertado_oof']:.2f}%"
)

# =============================================================================
# 5. Evaluación en conjunto de prueba con el modelo congelado
# =============================================================================
prob_test = modelo_congelado.predict_proba(X_test)[:, 1]
y_test_arr = y_test.to_numpy()

# Escenario base: no hacer nada (cero alertas)
tn_nada, fp_nada, fn_nada, tp_nada = [
    int(v) for v in confusion_matrix(y_test_arr, np.zeros_like(y_test_arr)).ravel()
]
costo_nada_cons = float(fn_nada * costo_fn_conservador + fp_nada * costo_fp)
costo_nada_cent = float(fn_nada * costo_fn_central + fp_nada * costo_fp)

escenarios_eval = [
    ("No hacer nada (referencia)", None),
    ("Umbral estándar 0.50", 0.50),
    ("Umbral congelado (Riesgo Crítico)", float(UMBRAL_CONGELADO)),
    ("Umbral económico operable (Recall OOF >= 0.80)", float(umbral_economico)),
]

if abs(umbral_min_cons - umbral_min_cent) < 1e-9:
    escenarios_eval.append(
        ("Umbral de costo mínimo puro (conservador y central)", float(umbral_min_cons))
    )
else:
    escenarios_eval.append(
        ("Umbral de costo mínimo puro (conservador)", float(umbral_min_cons))
    )
    escenarios_eval.append(
        ("Umbral de costo mínimo puro (central)", float(umbral_min_cent))
    )

filas_prueba = []
for nombre_esc, umbral_val in escenarios_eval:
    if umbral_val is None:
        pred_t = np.zeros_like(y_test_arr)
    else:
        pred_t = (prob_test >= umbral_val).astype(int)

    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_test_arr, pred_t).ravel()]
    rec = float(recall_score(y_test_arr, pred_t, zero_division=0))
    prec = float(precision_score(y_test_arr, pred_t, zero_division=0))
    acc = float(accuracy_score(y_test_arr, pred_t))
    pct_al = float(pred_t.mean() * 100.0)

    c_cons = float(fn * costo_fn_conservador + fp * costo_fp)
    c_cent = float(fn * costo_fn_central + fp * costo_fp)
    ah_cons = float(costo_nada_cons - c_cons)
    ah_cent = float(costo_nada_cent - c_cent)

    filas_prueba.append(
        {
            "escenario": nombre_esc,
            "umbral": umbral_val if umbral_val is not None else np.nan,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "recall": round(rec, 6),
            "precision": round(prec, 6),
            "exactitud": round(acc, 6),
            "pct_alertado": round(pct_al, 4),
            "costo_total_conservador": round(c_cons, 2),
            "ahorro_vs_nada_conservador": round(ah_cons, 2),
            "ahorro_pct_conservador": round((ah_cons / costo_nada_cons) * 100.0, 2),
            "costo_total_central": round(c_cent, 2),
            "ahorro_vs_nada_central": round(ah_cent, 2),
            "ahorro_pct_central": round((ah_cent / costo_nada_cent) * 100.0, 2),
        }
    )

df_prueba = pd.DataFrame(filas_prueba)
ruta_prueba_csv = RUTA_REPORTES / "27_evaluacion_umbrales_prueba.csv"
df_prueba.to_csv(ruta_prueba_csv, index=False, encoding="utf-8-sig")

print("\nEvaluación en prueba (n=5,961) con el modelo congelado:")
cols_resumen = [
    "escenario",
    "umbral",
    "recall",
    "precision",
    "exactitud",
    "pct_alertado",
    "costo_total_conservador",
    "ahorro_vs_nada_conservador",
    "costo_total_central",
    "ahorro_vs_nada_central",
]
print(df_prueba[cols_resumen].to_string(index=False))

# =============================================================================
# 6. Figura: 27_curva_costo_umbral.png (estilo UNITEC, 300 DPI)
# =============================================================================
fig, ax = plt.subplots(figsize=(15, 9))

costo_cent_miles = df_oof["costo_total_central"] / 1000.0
costo_cons_miles = df_oof["costo_total_conservador"] / 1000.0

# Serie principal en azul institucional #002D72 y escenario conservador de apoyo
ax.plot(
    df_oof["umbral"],
    costo_cent_miles,
    color=AZUL,
    linewidth=3.2,
    label="Costo total OOF central (u.m.)",
)
ax.plot(
    df_oof["umbral"],
    costo_cons_miles,
    color="#5B7DB1",
    linewidth=2.4,
    linestyle="-.",
    label="Costo total OOF conservador (u.m.)",
)

# Líneas de referencia: umbral congelado y umbral 0.50 como líneas punteadas
ax.axvline(
    UMBRAL_CONGELADO,
    color=AZUL,
    linestyle=":",
    linewidth=2.8,
    label=f"Umbral congelado = {UMBRAL_CONGELADO:.6f}",
)
ax.axvline(
    0.50,
    color="#4A4A4A",
    linestyle=":",
    linewidth=2.8,
    label="Umbral estándar = 0.500",
)

# Énfasis en cyan #00FFFF para el umbral económico operable
ax.axvline(
    umbral_economico,
    color=CIAN,
    linestyle="-",
    linewidth=3.6,
    label=f"Umbral económico operable = {umbral_economico:.3f}",
)

y_econ_cent = float(fila_econ["costo_total_central"]) / 1000.0
ax.scatter(
    [umbral_economico],
    [y_econ_cent],
    color=CIAN,
    edgecolor=AZUL,
    linewidth=2.0,
    s=130,
    zorder=6,
)

# Etiqueta de datos en #002D72 (nunca en cyan) en zona libre de curvas
ax.annotate(
    f"Económico: {umbral_economico:.3f}\n({y_econ_cent:,.1f} mil u.m.)",
    xy=(umbral_economico, y_econ_cent),
    xytext=(0.028, 1750),
    color=AZUL,
    fontsize=18,
    fontweight="bold",
    arrowprops=dict(arrowstyle="->", color=AZUL, lw=2.2),
)

ax.set_xlabel("Umbral de probabilidad calibrada")
ax.set_ylabel("Costo total OOF (miles de u.m.)")
ax.set_title("Costo total OOF frente al umbral de decisión (entrenamiento)", pad=18)
ax.set_xlim(0.02, 0.60)
ax.legend(frameon=True, facecolor="white", edgecolor=AZUL, fontsize=15, loc="upper left")

plt.tight_layout()
ruta_fig = RUTA_FIGURAS / "27_curva_costo_umbral.png"
fig.savefig(ruta_fig, dpi=300)
plt.close(fig)

print("\nArchivos generados:")
print(f"  - {ruta_curva_csv}")
print(f"  - {ruta_prueba_csv}")
print(f"  - {ruta_fig}")
print("=" * 88)
