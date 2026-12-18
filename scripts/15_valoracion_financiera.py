"""
Retroalimentación del Avance 1 · Directriz 1 · Valoración financiera del ingreso en riesgo.

Qué hace (sin reentrenar ni cambiar el umbral congelado):
  1. Ingreso anual en riesgo = clientes × tasa base de fuga × ticket promedio × frecuencia anualizada.
  2. Valor monetario de un punto porcentual de retención.
  3. Matriz de confusión valorada en dos escenarios de costo del Falso Negativo:
       - Conservador: ticket × 6 compras futuras (supuesto de la Directiva 14).
       - Central: ticket × frecuencia anualizada (indicación del máster).
  4. Retorno de la campaña con el umbral operativo, según una eficacia supuesta de la oferta.
  5. Proyección del ahorro del conjunto de prueba (20 %) a la cartera completa.

Lee: datos/matriz_modelado.parquet, reportes/11_costos.csv
Escribe: reportes/15_ingreso_en_riesgo.csv, reportes/15_matriz_valorada.csv,
         reportes/15_retorno_campana.csv, reportes/figuras/avance2/15_costo_escenarios.png

Ejecución:  python scripts/15_valoracion_financiera.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ---------------------------------------------------------------------------
# 0. PARÁMETROS EDITABLES Y RUTAS
# ---------------------------------------------------------------------------
MONEDA = "L"                 # lempiras (confirmar con el equipo)
COMPRAS_HORIZONTE = 6        # escenario conservador: compras futuras perdidas por fuga
DIAS_ANIO = 365
EFICACIA_OFERTA = 0.30       # proporción de fugas detectadas que la oferta logra retener (supuesto)
SEMILLA = 42

RAIZ = Path(__file__).resolve().parent.parent
REP = RAIZ / "reportes"
FIG = REP / "figuras" / "avance2"
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(RAIZ / "scripts"))

AZUL, GRIS = "#002D72", "#8A97AB"
try:
    from estilo_unitec import aplicar_estilo
    aplicar_estilo()
except Exception:
    plt.rcParams.update({"axes.grid": False, "font.size": 18, "font.weight": "bold",
                         "axes.titlesize": 18, "axes.titleweight": "bold", "axes.labelsize": 18,
                         "axes.labelweight": "bold", "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight",
                         "figure.facecolor": "white", "axes.facecolor": "white"})

# ---------------------------------------------------------------------------
# 1. DATOS (solo lectura)
# ---------------------------------------------------------------------------
ruta_matriz = RAIZ / "datos" / "matriz_modelado.parquet"
matriz = (pd.read_parquet(ruta_matriz) if ruta_matriz.exists()
          else pd.read_csv(ruta_matriz.with_suffix(".csv"), encoding="utf-8-sig"))
costos11 = pd.read_csv(REP / "11_costos.csv", encoding="utf-8-sig")

y = matriz["churn"].astype(int)
X_tr, X_te, y_tr, y_te = train_test_split(matriz.drop(columns="churn"), y, test_size=0.20,
                                          stratify=y, random_state=SEMILLA)

def fila(df, texto):
    col = df.columns[0]
    return df[df[col].astype(str).str.lower().str.contains(texto.lower(), regex=False)].iloc[0]

ticket = float(costos11["ticket_promedio_train"].iloc[0])     # mismo ticket de la Directiva 14
costo_fp = float(costos11["costo_unitario_fp"].iloc[0])
frec_diaria = float(X_tr["orderfrequency"].mean())             # pedidos por día (entrenamiento)
frec_anual = frec_diaria * DIAS_ANIO
n_clientes = len(matriz)
tasa = float(y.mean())
n_fugas = int(y.sum())
clientes_punto = n_clientes * 0.01

costo_fn = {"Conservador (6 compras)": ticket * COMPRAS_HORIZONTE,
            "Central (frecuencia anualizada)": ticket * frec_anual}

# ---------------------------------------------------------------------------
# 2. INGRESO EN RIESGO
# ---------------------------------------------------------------------------
ingreso_riesgo = n_clientes * tasa * ticket * frec_anual
ingreso_riesgo_cons = n_fugas * ticket * COMPRAS_HORIZONTE
valor_punto = clientes_punto * ticket * frec_anual
pct_fugados_sin_frec = float((X_tr.loc[y_tr == 1, "orderfrequency"] == 0).mean() * 100)

resumen = pd.DataFrame([
    ["Clientes en la matriz de modelado", n_clientes, "clientes"],
    ["Tasa base de fuga", round(tasa * 100, 2), "%"],
    ["Clientes que se fugan", n_fugas, "clientes"],
    ["Ticket promedio (entrenamiento, Directiva 14)", round(ticket, 4), MONEDA],
    ["Frecuencia media (entrenamiento)", round(frec_diaria, 6), "pedidos por día"],
    ["Frecuencia anualizada", round(frec_anual, 2), "compras por año"],
    ["INGRESO ANUAL EN RIESGO (central)", round(ingreso_riesgo, 2), MONEDA],
    ["Ingreso en riesgo conservador (6 compras por fuga)", round(ingreso_riesgo_cons, 2), MONEDA],
    ["Clientes por punto porcentual de retención", round(clientes_punto, 1), "clientes"],
    ["Valor anual de un punto de retención (central)", round(valor_punto, 2), MONEDA],
    ["Costo de un Falso Negativo (conservador)", round(costo_fn["Conservador (6 compras)"], 2), MONEDA],
    ["Costo de un Falso Negativo (central)", round(costo_fn["Central (frecuencia anualizada)"], 2), MONEDA],
    ["Costo de un Falso Positivo", round(costo_fp, 2), MONEDA],
    ["Razón FN : FP (central)", round(costo_fn["Central (frecuencia anualizada)"] / costo_fp, 1), "veces"],
    ["Fugados con frecuencia 0 (entrenamiento)", round(pct_fugados_sin_frec, 1), "%"],
], columns=["concepto", "valor", "unidad"])
resumen["valor"] = resumen["valor"].astype(object)
resumen.to_csv(REP / "15_ingreso_en_riesgo.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------------------
# 3. MATRIZ DE CONFUSIÓN VALORADA (conteos de la Directiva 14, no se recalculan)
# ---------------------------------------------------------------------------
factor_cartera = n_clientes / len(X_te)
filas = []
for _, r in costos11.iterrows():
    for esc, cfn in costo_fn.items():
        costo = r["fn"] * cfn + r["fp"] * costo_fp
        filas.append({"escenario_decision": r["escenario"], "escenario_costo": esc,
                      "umbral": r["umbral"], "tn": int(r["tn"]), "fp": int(r["fp"]),
                      "fn": int(r["fn"]), "tp": int(r["tp"]), "costo_unitario_fn": cfn,
                      "costo_unitario_fp": costo_fp, "costo_fn_total": r["fn"] * cfn,
                      "costo_fp_total": r["fp"] * costo_fp, "costo_total_prueba": costo})
valorada = pd.DataFrame(filas)
base = valorada[valorada["escenario_decision"].str.contains("nada", case=False)].set_index("escenario_costo")["costo_total_prueba"]
valorada["ahorro_vs_nada_prueba"] = valorada["escenario_costo"].map(base) - valorada["costo_total_prueba"]
valorada["ahorro_pct"] = valorada["ahorro_vs_nada_prueba"] / valorada["escenario_costo"].map(base) * 100
valorada["ahorro_proyectado_cartera"] = valorada["ahorro_vs_nada_prueba"] * factor_cartera
valorada.to_csv(REP / "15_matriz_valorada.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------------------
# 4. RETORNO DE LA CAMPAÑA CON EL UMBRAL OPERATIVO
# ---------------------------------------------------------------------------
op = fila(costos11, "operativo")
alertas = int(op["tp"] + op["fp"])
inversion = alertas * costo_fp
retorno = []
for esc, cfn in costo_fn.items():
    protegido = op["tp"] * EFICACIA_OFERTA * cfn
    retorno.append({"escenario_costo": esc, "alertas_prueba": alertas, "fugas_detectadas": int(op["tp"]),
                    "eficacia_supuesta": EFICACIA_OFERTA, "inversion_campana": inversion,
                    "ingreso_protegido": protegido, "beneficio_neto": protegido - inversion,
                    "retorno_por_lempira": protegido / inversion,
                    "inversion_cartera": inversion * factor_cartera,
                    "beneficio_neto_cartera": (protegido - inversion) * factor_cartera})
retorno = pd.DataFrame(retorno)
retorno.to_csv(REP / "15_retorno_campana.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------------------
# 5. FIGURA: costo total por escenario de decisión y de costo
# ---------------------------------------------------------------------------
orden = list(costos11["escenario"])
fig, ax = plt.subplots(figsize=(15, 8))
pos = np.arange(len(orden)); ancho = 0.38
for k, (esc, color) in enumerate(zip(costo_fn, (GRIS, AZUL))):
    v = valorada[valorada["escenario_costo"] == esc].set_index("escenario_decision").loc[orden, "costo_total_prueba"] / 1000
    b = ax.bar(pos + (k - 0.5) * ancho, v, ancho, color=color, label=esc)
    ax.bar_label(b, fmt="%.0f", padding=3, fontsize=13, fontweight="bold")
etiquetas = ["No hacer nada", "Umbral 0.50", "Umbral operativo\n(20 %)", "Costo mínimo"][:len(orden)]
ax.set_xticks(pos, etiquetas)
ax.set_ylabel(f"Costo total del error (miles de {MONEDA})")
ax.set_title("Matriz de confusión valorada en el conjunto de prueba")
ax.legend(frameon=False)
fig.savefig(FIG / "15_costo_escenarios.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# 6. SALIDA EN CONSOLA
# ---------------------------------------------------------------------------
print("=" * 78)
print("VALORACIÓN FINANCIERA DEL INGRESO EN RIESGO (retroalimentación, directriz 1)")
print("=" * 78)
print(resumen.to_string(index=False))
print("\nMatriz valorada (conjunto de prueba):")
print(valorada[["escenario_decision", "escenario_costo", "fn", "fp", "costo_total_prueba",
                "ahorro_vs_nada_prueba", "ahorro_pct"]].round(1).to_string(index=False))
print(f"\nRetorno de la campaña (umbral operativo, eficacia supuesta {EFICACIA_OFERTA:.0%}):")
print(retorno[["escenario_costo", "inversion_campana", "ingreso_protegido", "retorno_por_lempira",
               "beneficio_neto_cartera"]].round(2).to_string(index=False))
print(f"\nArchivos: reportes/15_ingreso_en_riesgo.csv · 15_matriz_valorada.csv · 15_retorno_campana.csv")
print("Figura: reportes/figuras/avance2/15_costo_escenarios.png")
print("El modelo y el umbral congelados no se modificaron.")
