"""Fase V (Operacionalización): Calibración isotónica, umbral operativo y análisis de costos (AN74202)."""

from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

# Asegurar importación de módulos locales desde scripts/
RUTA_SCRIPTS = Path(__file__).resolve().parent
if str(RUTA_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(RUTA_SCRIPTS))

from estilo_unitec import aplicar_estilo, AZUL
from preprocesador import SEMILLA, VARIABLE_OBJETIVO

# Aplicar estilo gráfico institucional UNITEC (18 pt negrita, sin cuadrícula, 300 DPI)
aplicar_estilo()

# =========================================================================
# Parámetros editables de negocio y capacidad operativa
# =========================================================================
COMPRAS_HORIZONTE = 6
DESCUENTO = 0.20
COMPRAS_OFERTA = 2
CAPACIDAD = 0.20

# =========================================================================
# 1. Carga de datos, partición y modelo ganador del torneo CV
# =========================================================================
RAIZ_PROYECTO = RUTA_SCRIPTS.parent
RUTA_MATRIZ = RAIZ_PROYECTO / "datos" / "matriz_modelado.parquet"
RUTA_JOBLIB = RAIZ_PROYECTO / "modelos" / "torneo_candidatos.joblib"
RUTA_REPORTES = RAIZ_PROYECTO / "reportes"
RUTA_FIGURAS = RUTA_REPORTES / "figuras" / "avance2"

RUTA_REPORTES.mkdir(parents=True, exist_ok=True)
RUTA_FIGURAS.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(RUTA_MATRIZ)
X = df.drop(columns=[VARIABLE_OBJETIVO])
y = df[VARIABLE_OBJETIVO]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=SEMILLA,
)

candidatos = joblib.load(RUTA_JOBLIB)
ruta_torneo_cv = RUTA_REPORTES / "08_torneo_cv.csv"
if ruta_torneo_cv.exists():
    ganador_nombre = str(pd.read_csv(ruta_torneo_cv, encoding="utf-8-sig").iloc[0]["modelo"])
else:
    ganador_nombre = "HistGradientBoosting"

ganador_sin_calibrar = candidatos[ganador_nombre]
tasa_base_train = float(y_train.mean())
tasa_base_test = float(y_test.mean())
n_train = int(len(y_train))
n_test = int(len(y_test))

print("=" * 90)
print(f"FASE V - CALIBRACIÓN, UMBRAL OPERATIVO Y COSTOS: {ganador_nombre} (AN74202)")
print("=" * 90)
print(
    f"Parámetros de negocio: COMPRAS_HORIZONTE={COMPRAS_HORIZONTE}, DESCUENTO={DESCUENTO:.2f}, "
    f"COMPRAS_OFERTA={COMPRAS_OFERTA}, CAPACIDAD={CAPACIDAD:.2f}"
)

# =========================================================================
# 2. Calibración isotónica ajustada exclusivamente con entrenamiento
# =========================================================================
cv_cal = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
calibrador = CalibratedClassifierCV(
    estimator=clone(ganador_sin_calibrar),
    method="isotonic",
    cv=cv_cal,
)
calibrador.fit(X_train, y_train)

prob_test_antes = ganador_sin_calibrar.predict_proba(X_test)[:, 1]
prob_test_despues = calibrador.predict_proba(X_test)[:, 1]

brier_antes = float(brier_score_loss(y_test, prob_test_antes))
brier_despues = float(brier_score_loss(y_test, prob_test_despues))
prob_media_antes = float(np.mean(prob_test_antes))
prob_media_despues = float(np.mean(prob_test_despues))

print("\n1. Calibración isotónica (evaluada en prueba):")
print(f"  - Tasa base real en prueba:            {tasa_base_test:.4f} ({tasa_base_test * 100:.2f}%)")
print(f"  - Antes (sin calibrar):  Brier={brier_antes:.4f} | Probabilidad media={prob_media_antes:.4f}")
print(f"  - Después (isotónica):   Brier={brier_despues:.4f} | Probabilidad media={prob_media_despues:.4f}")

# =========================================================================
# 3. Umbral operativo (percentil 80 sobre probabilidades calibradas OOF en train)
# =========================================================================
cv_oof = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
probs_oof_calibradas = cross_val_predict(
    estimator=CalibratedClassifierCV(
        estimator=clone(ganador_sin_calibrar),
        method="isotonic",
        cv=cv_cal,
    ),
    X=X_train,
    y=y_train,
    cv=cv_oof,
    method="predict_proba",
    n_jobs=-1,
)[:, 1]

percentil_objetivo = (1.0 - CAPACIDAD) * 100.0
umbral_operativo = float(np.percentile(probs_oof_calibradas, percentil_objetivo))

# Aplicación única al conjunto de prueba
y_pred_operativo = (prob_test_despues >= umbral_operativo).astype(int)
alertas_test = int(y_pred_operativo.sum())
pct_alertas_test = (alertas_test / n_test) * 100.0

acc_op = float(accuracy_score(y_test, y_pred_operativo))
prec_op = float(precision_score(y_test, y_pred_operativo, zero_division=0))
rec_op = float(recall_score(y_test, y_pred_operativo, zero_division=0))
f1_op = float(f1_score(y_test, y_pred_operativo, zero_division=0))
tn_op, fp_op, fn_op, tp_op = [int(v) for v in confusion_matrix(y_test, y_pred_operativo).ravel()]

print("\n2. Umbral operativo (percentil 80 de OOF en entrenamiento -> top 20%):")
print(f"  - Umbral operativo fijado en train OOF: {umbral_operativo:.4f}")
print(
    f"  - En prueba: alertas={alertas_test:,} de {n_test:,} ({pct_alertas_test:.2f}%) | "
    f"Recall={rec_op:.4f} | Precisión={prec_op:.4f} | F1={f1_op:.4f} | Exactitud={acc_op:.4f}"
)
print(f"  - Matriz de confusión (umbral operativo): TN={tn_op:,}, FP={fp_op:,}, FN={fn_op:,}, TP={tp_op:,}")

# =========================================================================
# 4. Métricas operativas de ranking (Recall@Top20% y Lift@Top10%)
# =========================================================================
orden_desc = np.argsort(-prob_test_despues, kind="mergesort")
y_test_ordenado = y_test.to_numpy()[orden_desc]

k_top20 = int(round(0.20 * n_test))
k_top10 = int(round(0.10 * n_test))

recall_top20 = float(y_test_ordenado[:k_top20].sum() / y_test.sum())
tasa_top10 = float(y_test_ordenado[:k_top10].mean())
lift_top10 = float(tasa_top10 / tasa_base_test)

print("\n3. Métricas operativas en prueba (ranking calibrado):")
print(f"  - Recall en el 20% superior (k={k_top20:,}): {recall_top20:.4f} ({recall_top20 * 100:.2f}% de las fugas)")
print(
    f"  - Lift en el 10% superior (k={k_top10:,}):   {lift_top10:.2f}x "
    f"(tasa de fuga={tasa_top10 * 100:.2f}% vs base={tasa_base_test * 100:.2f}%)"
)

# =========================================================================
# 5. Análisis de costos y búsqueda del umbral de costo mínimo en OOF
# =========================================================================
# Ticket promedio calculado únicamente con entrenamiento (sin fuga de prueba)
ticket_promedio_train = float(X_train["avgordersize"].mean())
costo_fn = float(COMPRAS_HORIZONTE * ticket_promedio_train)
costo_fp = float(DESCUENTO * COMPRAS_OFERTA * ticket_promedio_train)
razon_costos = float(costo_fn / costo_fp)

# Escenario A: No hacer nada (y_pred = 0)
tn_nada, fp_nada, fn_nada, tp_nada = [int(v) for v in confusion_matrix(y_test, np.zeros(n_test, dtype=int)).ravel()]
costo_nada = float(fn_nada * costo_fn + fp_nada * costo_fp)

# Escenario B: Modelo sin calibrar con umbral 0.50
y_pred_050 = (prob_test_antes >= 0.50).astype(int)
tn_050, fp_050, fn_050, tp_050 = [int(v) for v in confusion_matrix(y_test, y_pred_050).ravel()]
costo_050 = float(fn_050 * costo_fn + fp_050 * costo_fp)

# Escenario C: Modelo calibrado con umbral operativo (percentil 80)
costo_operativo = float(fn_op * costo_fn + fp_op * costo_fp)

# Búsqueda del umbral de costo mínimo en probabilidades OOF del entrenamiento
umbrales_grid = np.linspace(0.01, 0.95, 189)
costos_oof = []
pct_senalados_oof = []
y_train_arr = y_train.to_numpy()

for u in umbrales_grid:
    pred_u = (probs_oof_calibradas >= u).astype(int)
    fn_u = int(((y_train_arr == 1) & (pred_u == 0)).sum())
    fp_u = int(((y_train_arr == 0) & (pred_u == 1)).sum())
    costos_oof.append(fn_u * costo_fn + fp_u * costo_fp)
    pct_senalados_oof.append(float(pred_u.mean() * 100.0))

costos_oof = np.array(costos_oof)
pct_senalados_oof = np.array(pct_senalados_oof)
idx_opt = int(np.argmin(costos_oof))
umbral_costo_min = float(umbrales_grid[idx_opt])
pct_base_costo_min_oof = float(pct_senalados_oof[idx_opt])
costo_min_oof = float(costos_oof[idx_opt])

# Evaluación informativa del umbral de costo mínimo en prueba
y_pred_opt_test = (prob_test_despues >= umbral_costo_min).astype(int)
tn_opt, fp_opt, fn_opt, tp_opt = [int(v) for v in confusion_matrix(y_test, y_pred_opt_test).ravel()]
costo_opt_test = float(fn_opt * costo_fn + fp_opt * costo_fp)
pct_base_costo_min_test = float(y_pred_opt_test.mean() * 100.0)

print("\n4. Análisis de costos:")
print(
    f"  - Ticket promedio (train) = ${ticket_promedio_train:.2f} | "
    f"Costo FN = ${costo_fn:.2f} | Costo FP = ${costo_fp:.2f} | Razón FN/FP = {razon_costos:.1f}x"
)
print(f"  - Costo en prueba (No hacer nada):                    ${costo_nada:,.2f} (FN={fn_nada:,}, FP={fp_nada:,})")
print(f"  - Costo en prueba (Sin calibrar, umbral 0.50):        ${costo_050:,.2f} (FN={fn_050:,}, FP={fp_050:,})")
print(f"  - Costo en prueba (Calibrado, umbral operativo P80):  ${costo_operativo:,.2f} (FN={fn_op:,}, FP={fp_op:,})")
print(
    f"  - Umbral de costo mínimo OOF (train): {umbral_costo_min:.4f} -> señalaría al {pct_base_costo_min_oof:.2f}% de la base "
    f"(en prueba: {pct_base_costo_min_test:.2f}%, costo=${costo_opt_test:,.2f}, FN={fn_opt:,}, FP={fp_opt:,})"
)

# =========================================================================
# 6. Exportación de reportes CSV (UTF-8 con BOM)
# =========================================================================
filas_cal = [
    {
        "etapa": "Sin calibrar (prueba, umbral 0.50)",
        "brier": round(brier_antes, 6),
        "probabilidad_media": round(prob_media_antes, 6),
        "tasa_base_prueba": round(tasa_base_test, 6),
        "umbral": 0.50,
        "alertas_test": int(y_pred_050.sum()),
        "pct_base_alertada": round(float(y_pred_050.mean() * 100.0), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred_050)), 6),
        "precision": round(float(precision_score(y_test, y_pred_050, zero_division=0)), 6),
        "recall": round(float(recall_score(y_test, y_pred_050, zero_division=0)), 6),
        "f1": round(float(f1_score(y_test, y_pred_050, zero_division=0)), 6),
        "tn": tn_050,
        "fp": fp_050,
        "fn": fn_050,
        "tp": tp_050,
        "recall_top20": round(recall_top20, 6),
        "lift_top10": round(lift_top10, 4),
    },
    {
        "etapa": "Calibrado isotónico (prueba, umbral operativo P80)",
        "brier": round(brier_despues, 6),
        "probabilidad_media": round(prob_media_despues, 6),
        "tasa_base_prueba": round(tasa_base_test, 6),
        "umbral": round(umbral_operativo, 6),
        "alertas_test": alertas_test,
        "pct_base_alertada": round(pct_alertas_test, 4),
        "accuracy": round(acc_op, 6),
        "precision": round(prec_op, 6),
        "recall": round(rec_op, 6),
        "f1": round(f1_op, 6),
        "tn": tn_op,
        "fp": fp_op,
        "fn": fn_op,
        "tp": tp_op,
        "recall_top20": round(recall_top20, 6),
        "lift_top10": round(lift_top10, 4),
    },
]

df_cal = pd.DataFrame(filas_cal)
ruta_cal_csv = RUTA_REPORTES / "11_calibracion.csv"
df_cal.to_csv(ruta_cal_csv, index=False, encoding="utf-8-sig")

filas_costos = [
    {
        "escenario": "No hacer nada (nadie alertado)",
        "conjunto": "Prueba (n=5,961)",
        "umbral": np.nan,
        "pct_base_alertada": 0.0,
        "ticket_promedio_train": round(ticket_promedio_train, 4),
        "costo_unitario_fn": round(costo_fn, 4),
        "costo_unitario_fp": round(costo_fp, 4),
        "razon_fn_fp": round(razon_costos, 4),
        "tn": tn_nada,
        "fp": fp_nada,
        "fn": fn_nada,
        "tp": tp_nada,
        "costo_total": round(costo_nada, 2),
        "ahorro_vs_nada": 0.0,
    },
    {
        "escenario": "Modelo sin calibrar (umbral 0.50)",
        "conjunto": "Prueba (n=5,961)",
        "umbral": 0.50,
        "pct_base_alertada": round(float(y_pred_050.mean() * 100.0), 4),
        "ticket_promedio_train": round(ticket_promedio_train, 4),
        "costo_unitario_fn": round(costo_fn, 4),
        "costo_unitario_fp": round(costo_fp, 4),
        "razon_fn_fp": round(razon_costos, 4),
        "tn": tn_050,
        "fp": fp_050,
        "fn": fn_050,
        "tp": tp_050,
        "costo_total": round(costo_050, 2),
        "ahorro_vs_nada": round(costo_nada - costo_050, 2),
    },
    {
        "escenario": "Umbral operativo (calibrado P80, capacidad 20%)",
        "conjunto": "Prueba (n=5,961)",
        "umbral": round(umbral_operativo, 6),
        "pct_base_alertada": round(pct_alertas_test, 4),
        "ticket_promedio_train": round(ticket_promedio_train, 4),
        "costo_unitario_fn": round(costo_fn, 4),
        "costo_unitario_fp": round(costo_fp, 4),
        "razon_fn_fp": round(razon_costos, 4),
        "tn": tn_op,
        "fp": fp_op,
        "fn": fn_op,
        "tp": tp_op,
        "costo_total": round(costo_operativo, 2),
        "ahorro_vs_nada": round(costo_nada - costo_operativo, 2),
    },
    {
        "escenario": "Umbral de costo mínimo (hallado en OOF train)",
        "conjunto": "Prueba (n=5,961) / ref. OOF",
        "umbral": round(umbral_costo_min, 6),
        "pct_base_alertada": round(pct_base_costo_min_test, 4),
        "ticket_promedio_train": round(ticket_promedio_train, 4),
        "costo_unitario_fn": round(costo_fn, 4),
        "costo_unitario_fp": round(costo_fp, 4),
        "razon_fn_fp": round(razon_costos, 4),
        "tn": tn_opt,
        "fp": fp_opt,
        "fn": fn_opt,
        "tp": tp_opt,
        "costo_total": round(costo_opt_test, 2),
        "ahorro_vs_nada": round(costo_nada - costo_opt_test, 2),
    },
]

df_costos = pd.DataFrame(filas_costos)
ruta_costos_csv = RUTA_REPORTES / "11_costos.csv"
df_costos.to_csv(ruta_costos_csv, index=False, encoding="utf-8-sig")

# =========================================================================
# 7. Figuras: 11_calibracion.png y 11_costo_umbral.png
# =========================================================================
# Figura 1: Curva de calibración (10 cuantiles) antes y después
prob_real_antes, prob_pred_antes = calibration_curve(
    y_test, prob_test_antes, n_bins=10, strategy="quantile"
)
prob_real_desp, prob_pred_desp = calibration_curve(
    y_test, prob_test_despues, n_bins=10, strategy="quantile"
)

fig_cal, ax_cal = plt.subplots(figsize=(12, 9))
ax_cal.plot(
    [0, 1],
    [0, 1],
    color="#4A4A4A",
    linestyle="--",
    linewidth=2.2,
    label="Calibración perfecta",
)
ax_cal.plot(
    prob_pred_antes,
    prob_real_antes,
    marker="s",
    markersize=8,
    linewidth=2.5,
    linestyle="--",
    color="#8A9BA8",
    label=f"Sin calibrar (Brier = {brier_antes:.4f})",
)
ax_cal.plot(
    prob_pred_desp,
    prob_real_desp,
    marker="o",
    markersize=9,
    linewidth=3.0,
    linestyle="-",
    color=AZUL,
    label=f"Calibrado isotónico (Brier = {brier_despues:.4f})",
)

ax_cal.set_xlabel("Probabilidad predicha media (10 cuantiles)")
ax_cal.set_ylabel("Fracción observada de fuga")
ax_cal.set_title(f"Curva de calibración en prueba: {ganador_nombre}", pad=18)
ax_cal.set_xlim(0.0, 1.0)
ax_cal.set_ylim(0.0, 1.0)
ax_cal.legend(frameon=True, facecolor="white", edgecolor=AZUL, loc="upper left")

plt.tight_layout()
ruta_fig_cal = RUTA_FIGURAS / "11_calibracion.png"
fig_cal.savefig(ruta_fig_cal)
plt.close(fig_cal)

# Figura 2: Costo total OOF por umbral (óptimo económico vs umbral operativo)
fig_cost, ax_cost = plt.subplots(figsize=(14, 8.5))
costos_oof_miles = costos_oof / 1000.0
ax_cost.plot(
    umbrales_grid,
    costos_oof_miles,
    color=AZUL,
    linewidth=3.0,
    label="Costo total OOF (FN + FP)",
)

ax_cost.axvline(
    umbral_costo_min,
    color="#4A4A4A",
    linestyle="--",
    linewidth=2.5,
    label=(
        f"Óptimo económico = {umbral_costo_min:.3f} "
        f"({pct_base_costo_min_oof:.1f}% base)"
    ),
)
ax_cost.axvline(
    umbral_operativo,
    color=AZUL,
    linestyle=":",
    linewidth=3.0,
    label=(
        f"Umbral operativo P80 = {umbral_operativo:.3f} "
        f"(capacidad {CAPACIDAD * 100:.0f}%)"
    ),
)

# Marcar el punto mínimo en la curva
ax_cost.scatter(
    [umbral_costo_min],
    [costo_min_oof / 1000.0],
    color="#4A4A4A",
    s=90,
    zorder=5,
)

ax_cost.set_xlabel("Umbral de probabilidad calibrada")
ax_cost.set_ylabel("Costo total fuera de muestra (miles $)")
ax_cost.set_title("Costo total fuera de muestra por umbral de decisión", pad=18)
ax_cost.set_xlim(0.0, 0.95)
ax_cost.legend(frameon=True, facecolor="white", edgecolor=AZUL, loc="lower right")

plt.tight_layout()
ruta_fig_cost = RUTA_FIGURAS / "11_costo_umbral.png"
fig_cost.savefig(ruta_fig_cost)
plt.close(fig_cost)

print("\nExportaciones generadas:")
print(f"  - Tabla de calibración: {ruta_cal_csv}")
print(f"  - Tabla de costos:      {ruta_costos_csv}")
print(f"  - Figura calibración:   {ruta_fig_cal}")
print(f"  - Figura costo/umbral:  {ruta_fig_cost}")
print("=" * 90)
