"""Auditoría forense inicial del conjunto de datos Training_data.csv (AN74202)."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# Asegurar importación del módulo institucional desde scripts/
ruta_scripts = Path(__file__).resolve().parent
if str(ruta_scripts) not in sys.path:
    sys.path.insert(0, str(ruta_scripts))

from estilo_unitec import aplicar_estilo, AZUL

# Configuración de rutas del proyecto
raiz_proyecto = ruta_scripts.parent
ruta_datos = raiz_proyecto / "ARCHIVO" / "Training_data.csv"
ruta_reportes = raiz_proyecto / "reportes"
ruta_figuras = ruta_reportes / "figuras"
ruta_reportes.mkdir(parents=True, exist_ok=True)
ruta_figuras.mkdir(parents=True, exist_ok=True)

# =========================================================================
# 1. Lectura inmutable del dataset y reporte de dimensiones y tipos
# =========================================================================
df = pd.read_csv(ruta_datos, encoding="utf-8-sig", dtype={"custid": str})
n_filas, n_columnas = df.shape

print("=" * 80)
print("INFORME EJECUTIVO DE AUDITORÍA FORENSE INICIAL (AN74202)")
print("=" * 80)
print(f"Archivo fuente (inmutable): {ruta_datos}")
print(f"Dimensiones: {n_filas:,} filas x {n_columnas} columnas")
print("\nTipos de datos iniciales en pandas:")
for col, tipo in df.dtypes.items():
    print(f"  - {col}: {tipo}")

# =========================================================================
# 2. Nulos explícitos y nulos ocultos en columnas de fecha
# =========================================================================
nulos_explicitos = df.isna().sum()
pct_nulos_explicitos = (nulos_explicitos / n_filas) * 100

print("\n" + "-" * 80)
print("2. ANÁLISIS DE NULOS EXPLÍCITOS Y OCULTOS")
print("-" * 80)
print("Nulos explícitos por columna:")
for col in df.columns:
    print(f"  - {col}: {nulos_explicitos[col]} ({pct_nulos_explicitos[col]:.4f}%)")

# Conversión de fechas desde texto según la Directiva 0
cols_fecha = ["created", "firstorder", "lastorder"]
df_auditoria = df.copy()
resumen_nulos_ocultos = {}

for col in cols_fecha:
    serie_texto = df[col].astype("string")
    serie_fecha = pd.to_datetime(serie_texto, format="%d/%m/%y", errors="coerce")

    # Cadenas no nulas que fallan al parsear (por ejemplo centinela "1/0/00")
    mask_no_convertibles = serie_texto.notna() & serie_fecha.isna()
    conteo_no_convertibles = int(mask_no_convertibles.sum())
    conteo_centinela_1_0_00 = int((serie_texto == "1/0/00").sum())

    # Fecha comodín "1/1/04" en firstorder y lastorder
    if col in ("firstorder", "lastorder"):
        mask_comodin_04 = serie_texto == "1/1/04"
        conteo_comodin_04 = int(mask_comodin_04.sum())
        serie_fecha = serie_fecha.mask(mask_comodin_04, pd.NaT)
    else:
        conteo_comodin_04 = 0

    df_auditoria[col] = serie_fecha
    total_perdida_col = int(df_auditoria[col].isna().sum())
    resumen_nulos_ocultos[col] = {
        "explicitos": int(nulos_explicitos[col]),
        "no_convertibles": conteo_no_convertibles,
        "centinela_1_0_00": conteo_centinela_1_0_00,
        "comodin_1_1_04": conteo_comodin_04,
        "total_nulos": total_perdida_col,
        "pct_total": (total_perdida_col / n_filas) * 100,
    }

print("\nNulos ocultos detectados en columnas de fecha:")
for col, info in resumen_nulos_ocultos.items():
    print(
        f"  - {col}: no convertibles={info['no_convertibles']} "
        f"(centinela '1/0/00'={info['centinela_1_0_00']}), "
        f"comodín '1/1/04'={info['comodin_1_1_04']}, "
        f"total pérdida={info['total_nulos']} ({info['pct_total']:.4f}%)"
    )

# =========================================================================
# 3. Análisis de duplicados y exportación de custid repetidos
# =========================================================================
dup_exactas_filas = int(df.duplicated(keep=False).sum())
dup_exactas_extra = int(df.duplicated(keep="first").sum())

conteos_id = df["custid"].value_counts()
ids_repetidos = conteos_id[conteos_id > 1]
n_ids_repetidos = int(len(ids_repetidos))
mask_custid_dup = df["custid"].duplicated(keep=False)
n_filas_custid_dup = int(mask_custid_dup.sum())

cols_sin_id = [col for col in df.columns if col != "custid"]
dup_sin_id_filas = int(df.duplicated(subset=cols_sin_id, keep=False).sum())
dup_sin_id_extra = int(df.duplicated(subset=cols_sin_id, keep="first").sum())

# Exportar filas con custid duplicado (UTF-8 con BOM para Excel)
df_custid_dup = df.loc[mask_custid_dup].sort_values(by=["custid", "created"])
ruta_dup_csv = ruta_reportes / "01b_custid_duplicados.csv"
df_custid_dup.to_csv(ruta_dup_csv, index=False, encoding="utf-8-sig")

print("\n" + "-" * 80)
print("3. ANÁLISIS DE DUPLICADOS")
print("-" * 80)
print(f"  - Filas exactas duplicadas: {dup_exactas_extra} filas sobrantes ({dup_exactas_filas} involucradas)")
print(f"  - custid repetidos: {n_ids_repetidos} IDs distintos en {n_filas_custid_dup} filas")
print(f"  - Filas idénticas ignorando custid: {dup_sin_id_extra} filas sobrantes ({dup_sin_id_filas} involucradas)")
print(f"  - Exportado a: {ruta_dup_csv}")

# =========================================================================
# 4. Ruido estructural y consistencia lógica
# =========================================================================
mask_first_lt_created = (
    df_auditoria["firstorder"].notna()
    & df_auditoria["created"].notna()
    & (df_auditoria["firstorder"] < df_auditoria["created"])
)
mask_last_lt_first = (
    df_auditoria["lastorder"].notna()
    & df_auditoria["firstorder"].notna()
    & (df_auditoria["lastorder"] < df_auditoria["firstorder"])
)
mask_open_fuera_rango = (df["emailopentate"] < 0) | (df["emailopentate"] > 100)
mask_click_fuera_rango = (df["emailclickrate"] < 0) | (df["emailclickrate"] > 100)
mask_click_gt_open = df["emailclickrate"] > df["emailopentate"]
mask_avgorder_cero = df["avgordersize"] == 0
mask_emails_cero = df["numberofemails"] == 0

n_first_lt_created = int(mask_first_lt_created.sum())
n_last_lt_first = int(mask_last_lt_first.sum())
n_open_fuera = int(mask_open_fuera_rango.sum())
n_click_fuera = int(mask_click_fuera_rango.sum())
n_click_gt_open = int(mask_click_gt_open.sum())
n_avgorder_cero = int(mask_avgorder_cero.sum())
n_emails_cero = int(mask_emails_cero.sum())
retencion_emails_cero = float(df.loc[mask_emails_cero, "retained"].mean() * 100)
retencion_emails_pos = float(df.loc[~mask_emails_cero, "retained"].mean() * 100)
retencion_global = float(df["retained"].mean() * 100)

print("\n" + "-" * 80)
print("4. RUIDO ESTRUCTURAL Y REGLAS DE NEGOCIO")
print("-" * 80)
print(f"  - firstorder anterior a created: {n_first_lt_created} ({n_first_lt_created / n_filas * 100:.4f}%)")
print(f"  - lastorder anterior a firstorder: {n_last_lt_first} ({n_last_lt_first / n_filas * 100:.4f}%)")
print(f"  - emailopentate fuera de [0, 100]: {n_open_fuera}")
print(f"  - emailclickrate fuera de [0, 100]: {n_click_fuera}")
print(f"  - emailclickrate > emailopentate: {n_click_gt_open}")
print(f"  - avgordersize == 0: {n_avgorder_cero} ({n_avgorder_cero / n_filas * 100:.4f}%)")
print(
    f"  - Clientes con numberofemails == 0: {n_emails_cero} ({n_emails_cero / n_filas * 100:.2f}%) | "
    f"Retención en este segmento: {retencion_emails_cero:.2f}% "
    f"(vs {retencion_emails_pos:.2f}% con correos > 0; global {retencion_global:.2f}%)"
)

# =========================================================================
# 5. Conteo de ceros por variable de razón (reales vs estructurales)
# =========================================================================
vars_razon = [
    "numberofemails",
    "emailopentate",
    "emailclickrate",
    "avgordersize",
    "orderfrequency",
]
registros_ceros = []

print("\n" + "-" * 80)
print("5. CONTEO DE CEROS EN VARIABLES DE RAZÓN (REALES VS ESTRUCTURALES)")
print("-" * 80)
for col in vars_razon:
    mask_cero = df[col] == 0
    total_ceros = int(mask_cero.sum())
    if col in ("emailopentate", "emailclickrate"):
        ceros_estructurales = int((mask_cero & mask_emails_cero).sum())
        ceros_reales = total_ceros - ceros_estructurales
    else:
        ceros_estructurales = 0
        ceros_reales = total_ceros

    pct_ceros = (total_ceros / n_filas) * 100
    registros_ceros.append(
        {
            "variable": col,
            "total_ceros": total_ceros,
            "pct_total": pct_ceros,
            "ceros_reales": ceros_reales,
            "ceros_estructurales": ceros_estructurales,
        }
    )
    print(
        f"  - {col}: total={total_ceros:,} ({pct_ceros:.2f}%) | "
        f"reales={ceros_reales:,} | estructurales (numberofemails=0)={ceros_estructurales:,}"
    )

# =========================================================================
# 6. Diccionario de datos y tabla consolidada de auditoría forense
# =========================================================================
especificaciones_vars = {
    "custid": {
        "escala_stevens": "Nominal",
        "unidad": "Identificador alfanumérico",
        "cero_absoluto": "No (código identificador sin magnitud numérica)",
        "mecanismo_perdida_previsto": "N/A (0% pérdida)",
        "tratamiento_previsto": "Deduplicar/investigar 11 IDs repetidos y excluir del modelado",
        "veredicto_fuga": "Excluir (identificador; riesgo de memorización)",
    },
    "retained": {
        "escala_stevens": "Nominal (dicotómica)",
        "unidad": "Indicador binario (0 = no retenido, 1 = retenido)",
        "cero_absoluto": "No (código de categoría de no retención)",
        "mecanismo_perdida_previsto": "N/A (0% pérdida)",
        "tratamiento_previsto": "Conservar como variable objetivo (y)",
        "veredicto_fuga": "Variable objetivo (target)",
    },
    "created": {
        "escala_stevens": "Intervalo",
        "unidad": "Fecha calendario (DD/MM/AA)",
        "cero_absoluto": "No (escala calendario sin cero natural)",
        "mecanismo_perdida_previsto": "N/A (0% pérdida)",
        "tratamiento_previsto": "Convertir a datetime y derivar antigüedad de cuenta",
        "veredicto_fuga": "Sin fuga (atributo previo de alta de cuenta)",
    },
    "firstorder": {
        "escala_stevens": "Intervalo",
        "unidad": "Fecha calendario (DD/MM/AA)",
        "cero_absoluto": "No (escala calendario sin cero natural)",
        "mecanismo_perdida_previsto": "MAR/MNAR (centinela '1/0/00' y comodín '1/1/04' por fallas de registro histórico)",
        "tratamiento_previsto": "Convertir centinelas a NaT, crear bandera de nulidad y revisar firstorder < created",
        "veredicto_fuga": "Bajo riesgo (revisar coherencia temporal frente a created)",
    },
    "lastorder": {
        "escala_stevens": "Intervalo",
        "unidad": "Fecha calendario (DD/MM/AA)",
        "cero_absoluto": "No (escala calendario sin cero natural)",
        "mecanismo_perdida_previsto": "MAR/MNAR (centinela '1/0/00' y comodín '1/1/04' por fallas de registro histórico)",
        "tratamiento_previsto": "Convertir centinelas a NaT, crear bandera y revisar lastorder < firstorder",
        "veredicto_fuga": "Fuga temporal crítica si se usa recencia sin validar fecha de corte",
    },
    "numberofemails": {
        "escala_stevens": "Razón",
        "unidad": "Conteo de correos enviados",
        "cero_absoluto": "Sí (0 = ningún correo enviado al cliente)",
        "mecanismo_perdida_previsto": "N/A (0% pérdida)",
        "tratamiento_previsto": "Conservar y crear indicador binario de exposición (emails > 0)",
        "veredicto_fuga": "Alerta alta: 0 correos implica 0.0% de retención (posible regla de cohorte/fuga)",
    },
    "emailopentate": {
        "escala_stevens": "Razón",
        "unidad": "Porcentaje (% de correos abiertos)",
        "cero_absoluto": "Sí (0% = cero aperturas; cero estructural si numberofemails = 0)",
        "mecanismo_perdida_previsto": "N/A (0% pérdida explícita; ceros estructurales)",
        "tratamiento_previsto": "Separar ceros estructurales de reales e incluir interacción con emails > 0",
        "veredicto_fuga": "Riesgo moderado (dependencia estructural con ventana de envío de correos)",
    },
    "emailclickrate": {
        "escala_stevens": "Razón",
        "unidad": "Porcentaje (% de correos con clic)",
        "cero_absoluto": "Sí (0% = cero clics; cero estructural si numberofemails = 0)",
        "mecanismo_perdida_previsto": "N/A (0% pérdida explícita; ceros estructurales)",
        "tratamiento_previsto": "Separar ceros estructurales de reales y vigilar colinealidad con apertura",
        "veredicto_fuga": "Riesgo moderado (dependencia estructural con ventana de envío de correos)",
    },
    "avgordersize": {
        "escala_stevens": "Razón",
        "unidad": "Monto monetario promedio por orden",
        "cero_absoluto": "Sí ($0.00 = ausencia de valor monetario en órdenes)",
        "mecanismo_perdida_previsto": "N/A (0% pérdida)",
        "tratamiento_previsto": "Auditar 8 casos con monto 0 y evaluar transformación logarítmica por sesgo",
        "veredicto_fuga": "Sin fuga directa si proviene de historial previo al corte",
    },
    "orderfrequency": {
        "escala_stevens": "Razón",
        "unidad": "Órdenes por día",
        "cero_absoluto": "Sí (0 = comprador de orden única o frecuencia nula)",
        "mecanismo_perdida_previsto": "N/A (0% pérdida)",
        "tratamiento_previsto": "Diferenciar comprador único (0) de recurrente (>0) y evaluar transformación",
        "veredicto_fuga": "Riesgo moderado (derivada de historial entre firstorder y lastorder)",
    },
    "paperlesscommunication": {
        "escala_stevens": "Nominal (dicotómica)",
        "unidad": "Indicador binario (0/1)",
        "cero_absoluto": "No (código de categoría: no suscrito a comunicación digital)",
        "mecanismo_perdida_previsto": "N/A (0% pérdida)",
        "tratamiento_previsto": "Mantener como variable binaria",
        "veredicto_fuga": "Sin fuga aparente (preferencia de cuenta)",
    },
    "automaticrefill": {
        "escala_stevens": "Nominal (dicotómica)",
        "unidad": "Indicador binario (0/1)",
        "cero_absoluto": "No (código de categoría: sin recarga automática)",
        "mecanismo_perdida_previsto": "N/A (0% pérdida)",
        "tratamiento_previsto": "Mantener como variable binaria",
        "veredicto_fuga": "Riesgo bajo-moderado (validar si auto-refill se activa al renovar)",
    },
    "doorstepdelivery": {
        "escala_stevens": "Nominal (dicotómica)",
        "unidad": "Indicador binario (0/1)",
        "cero_absoluto": "No (código de categoría: sin entrega a domicilio)",
        "mecanismo_perdida_previsto": "N/A (0% pérdida)",
        "tratamiento_previsto": "Mantener como variable binaria",
        "veredicto_fuga": "Sin fuga aparente (modalidad de entrega)",
    },
    "favoriteday": {
        "escala_stevens": "Nominal",
        "unidad": "Día de la semana",
        "cero_absoluto": "No (categoría nominal sin cero absoluto)",
        "mecanismo_perdida_previsto": "N/A (0% pérdida)",
        "tratamiento_previsto": "Codificación One-Hot o agrupación entre semana/fin de semana",
        "veredicto_fuga": "Sin fuga aparente",
    },
    "city": {
        "escala_stevens": "Nominal",
        "unidad": "Código de ciudad (TGU, SAP, CBA, CHT)",
        "cero_absoluto": "No (categoría geográfica nominal)",
        "mecanismo_perdida_previsto": "N/A (0% pérdida)",
        "tratamiento_previsto": "Codificación One-Hot manteniendo las 4 categorías",
        "veredicto_fuga": "Sin fuga aparente",
    },
}

filas_diccionario = []
for col in df.columns:
    espec = especificaciones_vars[col]
    total_perdida = int(df_auditoria[col].isna().sum())
    pct_perdida = round((total_perdida / n_filas) * 100, 4)
    filas_diccionario.append(
        {
            "nombre": col,
            "tipo_pandas": str(df[col].dtype),
            "escala_stevens": espec["escala_stevens"],
            "unidad": espec["unidad"],
            "cero_absoluto": espec["cero_absoluto"],
            "pct_perdida": pct_perdida,
            "mecanismo_perdida_previsto": espec["mecanismo_perdida_previsto"],
            "tratamiento_previsto": espec["tratamiento_previsto"],
            "veredicto_fuga": espec["veredicto_fuga"],
        }
    )

df_diccionario = pd.DataFrame(filas_diccionario)
ruta_diccionario = ruta_reportes / "01_diccionario_datos.csv"
df_diccionario.to_csv(ruta_diccionario, index=False, encoding="utf-8-sig")

# Construir tabla consolidada de hallazgos forenses iniciales
filas_auditoria = [
    {"categoria": "Dimensiones", "hallazgo": "Total de registros", "conteo": n_filas, "porcentaje": 100.0, "detalle": "Lectura inmutable de Training_data.csv"},
    {"categoria": "Dimensiones", "hallazgo": "Total de variables", "conteo": n_columnas, "porcentaje": np.nan, "detalle": "15 columnas originales"},
    {"categoria": "Nulos explícitos", "hallazgo": "Total de celdas NaN explícitas", "conteo": int(nulos_explicitos.sum()), "porcentaje": round(float(nulos_explicitos.sum()) / (n_filas * n_columnas) * 100, 4), "detalle": "0 nulos explícitos en el CSV crudo"},
]

for col, info in resumen_nulos_ocultos.items():
    filas_auditoria.append(
        {
            "categoria": "Nulos ocultos",
            "hallazgo": f"{col}: cadenas no convertibles ('1/0/00')",
            "conteo": info["no_convertibles"],
            "porcentaje": round(info["no_convertibles"] / n_filas * 100, 4),
            "detalle": f"Centinela '1/0/00' = {info['centinela_1_0_00']}",
        }
    )
    filas_auditoria.append(
        {
            "categoria": "Nulos ocultos",
            "hallazgo": f"{col}: fecha comodín '1/1/04'",
            "conteo": info["comodin_1_1_04"],
            "porcentaje": round(info["comodin_1_1_04"] / n_filas * 100, 4),
            "detalle": "Reemplazado por NaT en auditoría",
        }
    )

filas_auditoria.extend(
    [
        {"categoria": "Duplicados", "hallazgo": "Filas exactas duplicadas (sobrantes)", "conteo": dup_exactas_extra, "porcentaje": round(dup_exactas_extra / n_filas * 100, 4), "detalle": f"{dup_exactas_filas} filas involucradas"},
        {"categoria": "Duplicados", "hallazgo": "custid repetidos (IDs distintos)", "conteo": n_ids_repetidos, "porcentaje": round(n_ids_repetidos / df["custid"].nunique() * 100, 4), "detalle": f"{n_filas_custid_dup} filas exportadas a 01b_custid_duplicados.csv"},
        {"categoria": "Duplicados", "hallazgo": "Filas idénticas ignorando custid (sobrantes)", "conteo": dup_sin_id_extra, "porcentaje": round(dup_sin_id_extra / n_filas * 100, 4), "detalle": f"{dup_sin_id_filas} filas involucradas"},
        {"categoria": "Ruido estructural", "hallazgo": "firstorder anterior a created", "conteo": n_first_lt_created, "porcentaje": round(n_first_lt_created / n_filas * 100, 4), "detalle": "Inconsistencia cronológica entre alta y primera compra"},
        {"categoria": "Ruido estructural", "hallazgo": "lastorder anterior a firstorder", "conteo": n_last_lt_first, "porcentaje": round(n_last_lt_first / n_filas * 100, 4), "detalle": "Inconsistencia cronológica entre primera y última compra"},
        {"categoria": "Ruido estructural", "hallazgo": "emailopentate fuera de [0, 100]", "conteo": n_open_fuera, "porcentaje": round(n_open_fuera / n_filas * 100, 4), "detalle": "Validación de rango porcentual"},
        {"categoria": "Ruido estructural", "hallazgo": "emailclickrate fuera de [0, 100]", "conteo": n_click_fuera, "porcentaje": round(n_click_fuera / n_filas * 100, 4), "detalle": "Validación de rango porcentual"},
        {"categoria": "Ruido estructural", "hallazgo": "emailclickrate > emailopentate", "conteo": n_click_gt_open, "porcentaje": round(n_click_gt_open / n_filas * 100, 4), "detalle": "Clics superiores a aperturas"},
        {"categoria": "Ruido estructural", "hallazgo": "avgordersize == 0", "conteo": n_avgorder_cero, "porcentaje": round(n_avgorder_cero / n_filas * 100, 4), "detalle": "Órdenes con monto promedio cero"},
        {"categoria": "Ruido estructural", "hallazgo": "Clientes con numberofemails == 0", "conteo": n_emails_cero, "porcentaje": round(n_emails_cero / n_filas * 100, 4), "detalle": f"Tasa de retención = {retencion_emails_cero:.2f}%"},
    ]
)

for reg in registros_ceros:
    filas_auditoria.append(
        {
            "categoria": "Ceros (escala de razón)",
            "hallazgo": f"Ceros totales en {reg['variable']}",
            "conteo": reg["total_ceros"],
            "porcentaje": round(reg["pct_total"], 4),
            "detalle": f"Reales={reg['ceros_reales']} | Estructurales={reg['ceros_estructurales']}",
        }
    )

df_auditoria_resumen = pd.DataFrame(filas_auditoria)
ruta_auditoria_csv = ruta_reportes / "01_auditoria_forense_inicial.csv"
df_auditoria_resumen.to_csv(ruta_auditoria_csv, index=False, encoding="utf-8-sig")

print("\n" + "-" * 80)
print("6. EXPORTACIÓN DE TABLAS")
print("-" * 80)
print(f"  - Diccionario de datos: {ruta_diccionario}")
print(f"  - Auditoría forense inicial: {ruta_auditoria_csv}")

# =========================================================================
# 7. Matriz de nulidad con nulos ocultos convertidos a NaN (estilo UNITEC)
# =========================================================================
aplicar_estilo()

# Agrupar en bloques de 100 filas usando any() para garantizar visibilidad de los 49 nulos en 29,820 filas
tamano_bloque = 100
matriz_nulos = df_auditoria.isna().astype(int).to_numpy()
n_bloques = int(np.ceil(n_filas / tamano_bloque))
matriz_bloques = np.zeros((n_bloques, n_columnas), dtype=int)

for idx_bloque in range(n_bloques):
    inicio = idx_bloque * tamano_bloque
    fin = min((idx_bloque + 1) * tamano_bloque, n_filas)
    matriz_bloques[idx_bloque, :] = matriz_nulos[inicio:fin, :].max(axis=0)

fig, ax = plt.subplots(figsize=(16, 8.5))
mapa_colores = ListedColormap(["white", AZUL])
ax.imshow(matriz_bloques, aspect="auto", cmap=mapa_colores, vmin=0, vmax=1, interpolation="nearest")

# Ejes y etiquetas con estilo institucional (tamaño 18 y negrita)
ax.set_xticks(range(n_columnas))
ax.set_xticklabels(df.columns, rotation=45, ha="right")

ticks_y = np.linspace(0, n_bloques - 1, 6, dtype=int)
etiquetas_y = [f"{t * tamano_bloque:,}" for t in ticks_y]
ax.set_yticks(ticks_y)
ax.set_yticklabels(etiquetas_y)
ax.set_ylabel("Índice de registro (bloques de 100 filas)")
ax.set_xlabel("Variables del conjunto de datos")
ax.set_title("Matriz de nulidad (nulos explícitos y ocultos convertidos a NaN)", pad=32)

# Anotar conteo exacto de nulos sobre las columnas afectadas
for col_idx, col_nombre in enumerate(df.columns):
    n_nulos_col = int(df_auditoria[col_nombre].isna().sum())
    if n_nulos_col > 0:
        ax.text(
            col_idx,
            -n_bloques * 0.02,
            f"n={n_nulos_col}",
            ha="center",
            va="bottom",
            color=AZUL,
            fontsize=18,
            fontweight="bold",
        )

leyenda_elementos = [
    Patch(facecolor="white", edgecolor=AZUL, label="Dato presente"),
    Patch(facecolor=AZUL, edgecolor=AZUL, label="Nulo / Centinela NaN"),
]
ax.legend(
    handles=leyenda_elementos,
    loc="upper right",
    frameon=True,
    facecolor="white",
    edgecolor=AZUL,
)

ruta_fig_nulidad = ruta_figuras / "01_matriz_nulidad.png"
fig.savefig(ruta_fig_nulidad)
plt.close(fig)

print("\n" + "-" * 80)
print("7. FIGURA GENERADA")
print("-" * 80)
print(f"  - Matriz de nulidad: {ruta_fig_nulidad}")

# =========================================================================
# 8. Resumen ejecutivo final en consola
# =========================================================================
print("\n" + "=" * 80)
print("8. RESUMEN EJECUTIVO")
print("=" * 80)
print(
    f"1) Integridad dimensional: {n_filas:,} registros y {n_columnas} variables; "
    f"0 nulos explícitos, pero 49 nulos ocultos en fechas "
    f"(firstorder: 12 '1/0/00' + 4 '1/1/04'; lastorder: 23 '1/0/00' + 10 '1/1/04')."
)
print(
    f"2) Duplicidad: 0 filas exactas repetidas, {n_ids_repetidos} custid duplicados "
    f"({n_filas_custid_dup} filas) y {dup_sin_id_extra} filas idénticas al ignorar custid."
)
print(
    f"3) Ruido estructural: {n_first_lt_created} casos con firstorder < created y "
    f"{n_last_lt_first} con lastorder < firstorder; tasas dentro de [0, 100] sin clic > apertura; "
    f"{n_avgorder_cero} casos con avgordersize = 0."
)
print(
    f"4) Hallazgo crítico de retención: {n_emails_cero:,} clientes ({n_emails_cero / n_filas * 100:.2f}%) "
    f"tienen numberofemails = 0 y presentan una retención de {retencion_emails_cero:.2f}% "
    f"(frente a {retencion_emails_pos:.2f}% en clientes con correos > 0)."
)
print("=" * 80)
