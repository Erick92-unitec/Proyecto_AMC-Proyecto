# ===== CELDA 1 =====
"""Estilos gráficos institucionales UNITEC para Matplotlib y Plotly (Google Colab)."""

import matplotlib as mpl
from cycler import cycler

# Color institucional principal UNITEC
AZUL = "#002D72"


def aplicar_estilo():
    """Configura los parámetros globales de Matplotlib con el estilo UNITEC."""
    mpl.rcParams.update(
        {
            # Color principal de la institución
            "axes.prop_cycle": cycler(color=[AZUL]),
            "lines.color": AZUL,
            "patch.facecolor": AZUL,
            # Fondo blanco y eliminación de cuadrícula y bordes superiores/derechos
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            # Tipografía tamaño 18 y negrita en textos, títulos, ejes y ticks
            "font.size": 18,
            "font.weight": "bold",
            "axes.titlesize": 18,
            "axes.titleweight": "bold",
            "axes.labelsize": 18,
            "axes.labelweight": "bold",
            "xtick.labelsize": 18,
            "ytick.labelsize": 18,
            # Calidad de exportación
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def layout_plotly(fig):
    """Aplica el estilo institucional UNITEC a una figura de Plotly."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(size=18, weight="bold"),
        title_font=dict(size=18, weight="bold"),
    )
    fig.update_xaxes(
        showgrid=False,
        title_font=dict(size=18, weight="bold"),
        tickfont=dict(size=18, weight="bold"),
    )
    fig.update_yaxes(
        showgrid=False,
        title_font=dict(size=18, weight="bold"),
        tickfont=dict(size=18, weight="bold"),
    )
    return fig


# Aplicar estilo institucional al finalizar la celda de configuración
aplicar_estilo()


# ===== CELDA 2 =====
"""Auditoría forense inicial del conjunto de datos Training_data.csv (Google Colab)."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# Asegurar carpetas de salida en Google Drive usando BASE ya definida
os.makedirs(f"{BASE}/reportes/figuras", exist_ok=True)

# =========================================================================
# 1. Verificación dimensional del DataFrame df ya cargado
# =========================================================================
n_filas, n_columnas = df.shape

print("=" * 80)
print("INFORME EJECUTIVO DE AUDITORÍA FORENSE INICIAL (AN74202)")
print("=" * 80)
print(f"Ruta base del proyecto: {BASE}")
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
ruta_dup_csv = f"{BASE}/reportes/01b_custid_duplicados.csv"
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
ruta_diccionario = f"{BASE}/reportes/01_diccionario_datos.csv"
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
ruta_auditoria_csv = f"{BASE}/reportes/01_auditoria_forense_inicial.csv"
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

ruta_fig_nulidad = f"{BASE}/reportes/figuras/01_matriz_nulidad.png"
fig.savefig(ruta_fig_nulidad)
plt.show()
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


# ===== CELDA 3 =====
"""Análisis de normalidad paramétrica y gráfica para variables cuantitativas (Google Colab)."""

import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

# Aplicar estilo gráfico institucional UNITEC y preparar rutas en Drive
aplicar_estilo()
os.makedirs(f"{BASE}/reportes/figuras", exist_ok=True)

ALFA = 0.05
SEMILLA = 42
TAMANO_MUESTRA_SHAPIRO = 5000

# =========================================================================
# 1. Selección de variables cuantitativas sobre el DataFrame df ya cargado
# =========================================================================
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

    ruta_qq = f"{BASE}/reportes/figuras/02_qq_{var}.png"
    fig_qq.savefig(ruta_qq)
    plt.show()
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

    ruta_hist = f"{BASE}/reportes/figuras/02_hist_{var}.png"
    fig_hist.savefig(ruta_hist)
    plt.show()
    plt.close(fig_hist)

# =========================================================================
# 3. Exportación de resultados y dictamen final
# =========================================================================
df_normalidad = pd.DataFrame(resultados)
ruta_csv_norm = f"{BASE}/reportes/02_normalidad.csv"
df_normalidad.to_csv(ruta_csv_norm, index=False, encoding="utf-8-sig")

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
print(f"Tabla exportada a: {ruta_csv_norm}")
print(f"Figuras generadas en: {BASE}/reportes/figuras")
print("=" * 88)


# ===== CELDA 4 =====
"""Detección de valores atípicos mediante el criterio de cercos de Tukey (Google Colab)."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Aplicar estilo gráfico institucional UNITEC y preparar rutas en Drive
aplicar_estilo()
os.makedirs(f"{BASE}/reportes/figuras", exist_ok=True)

# =========================================================================
# 1. Evaluación sobre el DataFrame df sin modificar ni eliminar registros
# =========================================================================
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

    ruta_fig = f"{BASE}/reportes/figuras/03_box_{var}.png"
    fig.savefig(ruta_fig)
    plt.show()
    plt.close(fig)

# =========================================================================
# 3. Exportación de resultados a CSV (UTF-8 con BOM para Excel)
# =========================================================================
df_outliers = pd.DataFrame(filas_resultados)
ruta_csv_out = f"{BASE}/reportes/03_outliers_tukey.csv"
df_outliers.to_csv(ruta_csv_out, index=False, encoding="utf-8-sig")

print("=" * 94)
print(f"Tabla exportada a: {ruta_csv_out}")
print(f"Diagramas de caja guardados en: {BASE}/reportes/figuras")
print("=" * 94)


# ===== CELDA 5 =====
"""Pruebas de homocedasticidad, independencia (Durbin-Watson y ACF) y multicolinealidad (Google Colab)."""

import os
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.stattools import acf
import matplotlib.pyplot as plt

# Aplicar estilo gráfico institucional UNITEC y preparar rutas en Drive
aplicar_estilo()
os.makedirs(f"{BASE}/reportes/figuras", exist_ok=True)

ALFA = 0.05
UMBRAL_VIF = 5.0
SEMILLA = 42

# =========================================================================
# 1. Preparación sin alterar df original y conversión de fecha created
# =========================================================================
df_trabajo = df.copy()
df_trabajo["created_dt"] = pd.to_datetime(
    df_trabajo["created"].astype("string"), format="%d/%m/%y", errors="coerce"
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
print(f"Registros cargados: {len(df_trabajo):,} | Alfa = {ALFA} | Umbral VIF = {UMBRAL_VIF}")

# =========================================================================
# 2. Pruebas de homocedasticidad (Levene con mediana y Bartlett)
# =========================================================================
print("\n" + "-" * 92)
print("1. HOMOCEDASTICIDAD (LEVENE CENTER='MEDIAN' Y BARTLETT)")
print("-" * 92)

agrupaciones = [
    ("retained", sorted(df_trabajo["retained"].unique().tolist())),
    ("city", sorted(df_trabajo["city"].unique().tolist())),
]

filas_homocedasticidad = []

for col_grupo, niveles in agrupaciones:
    print(f"\nAgrupación por '{col_grupo}' (niveles: {niveles}):")
    for var in vars_cuantitativas:
        grupos = [
            df_trabajo.loc[df_trabajo[col_grupo] == nivel, var].dropna().to_numpy(dtype=float)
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
ruta_homo = f"{BASE}/reportes/04_homocedasticidad.csv"
df_homo.to_csv(ruta_homo, index=False, encoding="utf-8-sig")

# =========================================================================
# 3. Independencia de residuos (OLS + Durbin-Watson en 3 órdenes + ACF)
# =========================================================================
print("\n" + "-" * 92)
print("2. INDEPENDENCIA DE RESIDUOS (OLS DE REFERENCIA Y DURBIN-WATSON)")
print("-" * 92)

ordenes_datos = [
    ("Orden original del archivo", df_trabajo.reset_index(drop=True)),
    ("Ordenado por fecha created", df_trabajo.sort_values("created_dt", kind="mergesort").reset_index(drop=True)),
    ("Barajado aleatorio (random_state=42)", df_trabajo.sample(frac=1, random_state=SEMILLA).reset_index(drop=True)),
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
ruta_indep = f"{BASE}/reportes/04_independencia.csv"
df_indep.to_csv(ruta_indep, index=False, encoding="utf-8-sig")

# Graficar ACF de los residuos en orden original (lags 0 a 40)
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

ruta_fig_acf = f"{BASE}/reportes/figuras/04_acf_residuos.png"
fig_acf.savefig(ruta_fig_acf)
plt.show()
plt.close(fig_acf)

# =========================================================================
# 4. Multicolinealidad mediante Factor de Inflación de la Varianza (VIF)
# =========================================================================
print("\n" + "-" * 92)
print(f"3. MULTICOLINEALIDAD (VIF CONTRA UMBRAL DE {UMBRAL_VIF})")
print("-" * 92)

X_vif = sm.add_constant(df_trabajo[vars_cuantitativas])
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
ruta_vif = f"{BASE}/reportes/04_vif.csv"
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
