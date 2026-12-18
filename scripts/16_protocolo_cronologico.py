"""
Retroalimentación del Avance 1 · Directriz 2 · Protocolo de las inconsistencias cronológicas.

Registros en los que la primera compra (firstorder) es anterior a la fecha de registro (created).

Protocolo formal:
  R1. Detección: firstorder < created  ->  ind_migrado = 1 (cliente migrado de un sistema anterior).
  R2. Inicio real de la relación = min(created, firstorder)  ->  antiguedad_neta = FECHA_REF - inicio real.
  R3. dias_a_1a_compra se recorta a 0 para estos registros (regla vigente del pipeline).
  R4. Prueba de sensibilidad: el campeón congelado se compara, con la misma validación cruzada,
      contra variantes que incorporan R1 y R2. Si ninguna mejora el AUC en más de una desviación
      estándar, se mantiene pipeline_campeon_v1 (no se reentrena ni se cambia el umbral).

Lee (solo lectura): ARCHIVO/Training_data.csv
Escribe: reportes/16_protocolo_cronologico.csv, reportes/16_cohortes_migrados.csv,
         reportes/16_sensibilidad_cronologica.csv, reportes/figuras/avance2/16_desfase_cronologico.png

Ejecución:  python scripts/16_protocolo_cronologico.py      (tarda 1 a 3 minutos)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   QuantileTransformer, StandardScaler)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

RAIZ = Path(__file__).resolve().parent.parent
REP = RAIZ / "reportes"
FIG = REP / "figuras" / "avance2"
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(RAIZ / "scripts"))

SEMILLA = 42
FECHA_REF = pd.Timestamp("2018-01-16")
HIPER = {"learning_rate": 0.1, "max_depth": 5, "max_iter": 200}   # campeón congelado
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
# 1. SANEAMIENTO IDÉNTICO A LA DIRECTIVA 9 (el CSV de ARCHIVO/ solo se lee)
# ---------------------------------------------------------------------------
d = pd.read_csv(RAIZ / "ARCHIVO" / "Training_data.csv", encoding="utf-8-sig", dtype={"custid": str})
for c in ["created", "firstorder", "lastorder"]:
    t = d[c].astype("string")
    d[c] = pd.to_datetime(t.where(~t.isin(["1/0/00", "1/1/04"])), format="%d/%m/%y", errors="coerce")
rep = d[d["custid"].duplicated(keep=False)].groupby("custid")["retained"].nunique()
d = d[~d["custid"].isin(rep[rep > 1].index)]
d = d.sort_values("created", na_position="first").drop_duplicates("custid", keep="last").sort_index()
d["churn"] = 1 - d["retained"]

# ---------------------------------------------------------------------------
# 2. PROTOCOLO R1-R3
# ---------------------------------------------------------------------------
d["ind_migrado"] = (d["firstorder"] < d["created"]).astype(int)                     # R1
d["inicio_real"] = d[["created", "firstorder"]].min(axis=1)                         # R2
d["antiguedad_dias"] = (FECHA_REF - d["created"]).dt.days
d["antiguedad_neta"] = (FECHA_REF - d["inicio_real"]).dt.days
d["dias_a_1a_compra"] = (d["firstorder"] - d["created"]).dt.days.clip(lower=0)      # R3

mig = d[d["ind_migrado"] == 1]
desfase = (mig["created"] - mig["firstorder"]).dt.days
resumen = pd.DataFrame([
    ["Registros con firstorder < created", len(mig)],
    ["Porcentaje de la matriz (%)", round(len(mig) / len(d) * 100, 2)],
    ["Desfase mínimo (días)", int(desfase.min())],
    ["Desfase mediano (días)", float(desfase.median())],
    ["Desfase máximo (días)", int(desfase.max())],
    ["Tasa de fuga de los migrados (%)", round(mig["churn"].mean() * 100, 2)],
    ["Tasa de fuga del resto (%)", round(d.loc[d["ind_migrado"] == 0, "churn"].mean() * 100, 2)],
    ["Corrección media de la antigüedad (días)", round((d["antiguedad_neta"] - d["antiguedad_dias"])[d["ind_migrado"] == 1].mean(), 1)],
], columns=["control", "valor"])
resumen["valor"] = resumen["valor"].astype(object)
resumen.to_csv(REP / "16_protocolo_cronologico.csv", index=False, encoding="utf-8-sig")

cohortes = (mig.assign(anio_registro=mig["created"].dt.year)
               .groupby("anio_registro")
               .agg(registros=("custid", "size"), tasa_fuga_pct=("churn", lambda s: s.mean() * 100),
                    desfase_mediano_dias=("created", lambda s: float((s - mig.loc[s.index, "firstorder"]).dt.days.median())))
               .reset_index())
cohortes.to_csv(REP / "16_cohortes_migrados.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------------------
# 3. R4 · PRUEBA DE SENSIBILIDAD (validación cruzada en entrenamiento; el campeón no se toca)
# ---------------------------------------------------------------------------
BASE_COLS = ["avgordersize", "dias_a_1a_compra", "orderfrequency", "city", "favoriteday",
             "paperlesscommunication", "automaticrefill", "doorstepdelivery"]


def pipeline(var_antig, extra):
    prep = ColumnTransformer([
        ("log", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("log", FunctionTransformer(np.log1p)), ("z", StandardScaler())]),
         ["avgordersize", "dias_a_1a_compra"]),
        ("rango", Pipeline([("q", QuantileTransformer(output_distribution="normal", n_quantiles=1000,
                                                      random_state=SEMILLA)), ("z", StandardScaler())]),
         ["orderfrequency"]),
        ("z", StandardScaler(), [var_antig]),
        ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore"), ["city", "favoriteday"]),
        ("bin", "passthrough", ["paperlesscommunication", "automaticrefill", "doorstepdelivery"] + extra),
    ])
    return Pipeline([("prep", prep), ("m", HistGradientBoostingClassifier(
        class_weight="balanced", random_state=SEMILLA, **HIPER))])


variantes = [
    ("A · Campeón congelado (created original, recorte a 0)", "antiguedad_dias", []),
    ("B · Antigüedad neta (inicio real)", "antiguedad_neta", []),
    ("C · Campeón + ind_migrado", "antiguedad_dias", ["ind_migrado"]),
    ("D · Antigüedad neta + ind_migrado", "antiguedad_neta", ["ind_migrado"]),
]
y = d["churn"].astype(int)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
filas = []
for nombre, var_antig, extra in variantes:
    X = d[BASE_COLS + [var_antig] + extra]
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEMILLA)
    r = cross_validate(pipeline(var_antig, extra), X_tr, y_tr, cv=cv, n_jobs=-1,
                       scoring={"auc": "roc_auc", "recall": "recall", "ap": "average_precision"})
    filas.append({"variante": nombre, "auc_cv_media": r["test_auc"].mean(), "auc_cv_de": r["test_auc"].std(),
                  "recall_cv_media": r["test_recall"].mean(), "recall_cv_de": r["test_recall"].std(),
                  "pr_auc_cv": r["test_ap"].mean()})
    print(f"{nombre}: AUC {r['test_auc'].mean():.4f} ± {r['test_auc'].std():.4f}")
sens = pd.DataFrame(filas)
ref = sens.iloc[0]
sens["dif_auc_vs_campeon"] = sens["auc_cv_media"] - ref["auc_cv_media"]
sens["supera_1_de"] = sens["dif_auc_vs_campeon"] > ref["auc_cv_de"]
mejora = bool(sens["supera_1_de"].iloc[1:].any())
sens["dictamen"] = np.where(sens.index == 0, "Referencia",
                            np.where(sens["supera_1_de"], "Mejora material: evaluar pipeline v2",
                                     "Sin mejora material"))
sens.to_csv(REP / "16_sensibilidad_cronologica.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------------------
# 4. FIGURA: desfase y tasa de fuga
# ---------------------------------------------------------------------------
fig, ejes = plt.subplots(1, 2, figsize=(17, 7))
ejes[0].hist(desfase, bins=range(0, int(desfase.max()) + 2), color=AZUL)
ejes[0].set_xlabel("Días entre la primera compra y el registro")
ejes[0].set_ylabel("Registros")
ejes[0].set_title(f"Desfase de los {len(mig)} registros inconsistentes")
tasas = [d.loc[d["ind_migrado"] == 0, "churn"].mean() * 100, mig["churn"].mean() * 100]
b = ejes[1].bar(["Resto de clientes", "Clientes migrados"], tasas, color=[GRIS, AZUL])
ejes[1].bar_label(b, fmt="%.1f%%", padding=3, fontsize=16, fontweight="bold")
ejes[1].set_ylabel("Tasa de fuga (%)")
ejes[1].set_title("Tasa de fuga según el indicador")
ejes[1].set_ylim(0, max(tasas) * 1.25)
fig.tight_layout()
fig.savefig(FIG / "16_desfase_cronologico.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# 5. SALIDA
# ---------------------------------------------------------------------------
print("=" * 78)
print("PROTOCOLO DE INCONSISTENCIAS CRONOLÓGICAS (retroalimentación, directriz 2)")
print("=" * 78)
print(resumen.to_string(index=False))
print("\nCohortes de registro de los migrados:")
print(cohortes.round(2).to_string(index=False))
print("\nSensibilidad (validación cruzada de 5 pliegues, entrenamiento):")
print(sens[["variante", "auc_cv_media", "auc_cv_de", "recall_cv_media", "dif_auc_vs_campeon", "dictamen"]]
      .round(4).to_string(index=False))
print("\nDICTAMEN:", "Alguna variante mejora más de 1 DE: evaluar un pipeline_campeon_v2 documentado."
      if mejora else "Ninguna variante mejora más de 1 DE: se mantiene pipeline_campeon_v1 congelado.")
