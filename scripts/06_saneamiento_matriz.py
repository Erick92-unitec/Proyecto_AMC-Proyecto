"""Fase IV (Paso 1): Saneamiento de registros, resolución de duplicados y matriz de modelado (AN74202)."""

from pathlib import Path
import pandas as pd

# =========================================================================
# 1. Configuración de rutas y constantes del pipeline
# =========================================================================
RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
RUTA_DATOS_CRUDOS = RAIZ_PROYECTO / "ARCHIVO" / "Training_data.csv"
RUTA_DATOS_PROCESADOS = RAIZ_PROYECTO / "datos"
RUTA_REPORTES = RAIZ_PROYECTO / "reportes"

RUTA_DATOS_PROCESADOS.mkdir(parents=True, exist_ok=True)
RUTA_REPORTES.mkdir(parents=True, exist_ok=True)

# Constante fija del pipeline: último alta observado en 'created' (2018-01-16).
# Se fija explícitamente para garantizar reproducibilidad en inferencia futura
# sin depender de recalcular máximos dinámicos sobre los datos.
FECHA_REFERENCIA = pd.Timestamp("2018-01-16")

# Textos centinela detectados en auditoría que representan fechas ausentes
CENTINELAS_FECHA = ("1/0/00", "1/1/04")
COLUMNAS_FECHA = ["created", "firstorder", "lastorder"]

# Esquema final de la matriz de modelado (sin fuga de información ni ID)
VARS_NUMERICAS = ["avgordersize", "orderfrequency", "dias_a_1a_compra", "antiguedad_dias"]
VARS_NOMINALES = ["city", "favoriteday"]
VARS_BINARIAS = ["paperlesscommunication", "automaticrefill", "doorstepdelivery"]
VARIABLE_OBJETIVO = "churn"
COLUMNAS_MATRIZ = VARS_NUMERICAS + VARS_NOMINALES + VARS_BINARIAS + [VARIABLE_OBJETIVO]

# =========================================================================
# 2. Lectura inmutable (Directiva 0-B) y conversión de centinelas a NaN
# =========================================================================
df_crudo = pd.read_csv(RUTA_DATOS_CRUDOS, encoding="utf-8-sig", dtype={"custid": str})
n_filas_inicial = int(len(df_crudo))
n_columnas_inicial = int(df_crudo.shape[1])
n_ids_unicos_inicial = int(df_crudo["custid"].nunique())

df = df_crudo.copy()
conteos_centinelas = {}

for col in COLUMNAS_FECHA:
    serie_texto = df[col].astype("string").str.strip()
    n_explicitos = int(df[col].isna().sum())
    mask_1_0_00 = serie_texto == "1/0/00"
    mask_1_1_04 = serie_texto == "1/1/04"

    # Parseo estricto DD/MM/AA; los valores no válidos (como "1/0/00") pasan a NaT
    serie_fecha = pd.to_datetime(serie_texto, format="%d/%m/%y", errors="coerce")
    # Conversión explícita de ambos centinelas a NaT/NaN
    serie_fecha = serie_fecha.mask(mask_1_0_00 | mask_1_1_04, pd.NaT)
    df[col] = serie_fecha

    conteos_centinelas[col] = {
        "nulos_explicitos": n_explicitos,
        "centinela_1_0_00": int(mask_1_0_00.sum()),
        "centinela_1_1_04": int(mask_1_1_04.sum()),
        "total_nan": int(df[col].isna().sum()),
    }

print("=" * 84)
print("FASE IV - SANEAMIENTO Y CONSTRUCCIÓN DE MATRIZ DE MODELADO (AN74202)")
print("=" * 84)
print(f"Lectura inmutable: {n_filas_inicial:,} filas x {n_columnas_inicial} columnas ({n_ids_unicos_inicial:,} custid únicos)")
print("\nConversión de fechas y centinelas a NaN:")
for col, info in conteos_centinelas.items():
    print(
        f"  - {col}: explicitos={info['nulos_explicitos']}, "
        f"'1/0/00'={info['centinela_1_0_00']}, "
        f"'1/1/04'={info['centinela_1_1_04']}, "
        f"total NaN={info['total_nan']}"
    )

# =========================================================================
# 3. Resolución de los 11 custid duplicados
# =========================================================================
conteo_por_id = df["custid"].value_counts()
ids_duplicados = conteo_por_id[conteo_por_id > 1].index
n_ids_duplicados = int(len(ids_duplicados))
n_filas_en_duplicados = int(df["custid"].isin(ids_duplicados).sum())

# Calcular cuántas etiquetas retained distintas tiene cada custid
etiquetas_por_id = df.groupby("custid")["retained"].transform("nunique")

# Regla A: Etiquetas retained contradictorias -> eliminar todas sus filas
mask_contradictorios = df["custid"].isin(ids_duplicados) & (etiquetas_por_id > 1)
ids_contradictorios = sorted(df.loc[mask_contradictorios, "custid"].unique().tolist())
n_ids_contradictorios = int(len(ids_contradictorios))
n_filas_eliminadas_contradictorios = int(mask_contradictorios.sum())

# Regla B: Etiquetas retained coincidentes -> conservar el registro con created más reciente
mask_coincidentes = df["custid"].isin(ids_duplicados) & (etiquetas_por_id == 1)
ids_coincidentes = sorted(df.loc[mask_coincidentes, "custid"].unique().tolist())
n_ids_coincidentes = int(len(ids_coincidentes))
n_filas_involucradas_coincidentes = int(mask_coincidentes.sum())
n_filas_conservadas_coincidentes = n_ids_coincidentes
n_filas_eliminadas_coincidentes = n_filas_involucradas_coincidentes - n_filas_conservadas_coincidentes

# Aplicar eliminación de historias incompatibles y deduplicación por created más reciente
df_saneado = df.loc[~mask_contradictorios].copy()
df_saneado = df_saneado.sort_values(by="created", ascending=True, kind="mergesort")
df_saneado = df_saneado.drop_duplicates(subset=["custid"], keep="last")
# Restaurar el orden original del conjunto de datos tras resolver empates
df_saneado = df_saneado.sort_index().reset_index(drop=True)

n_filas_tras_dedup = int(len(df_saneado))
n_filas_eliminadas_total = n_filas_inicial - n_filas_tras_dedup
assert df_saneado["custid"].is_unique, "Error: persisten custid duplicados tras el saneamiento."

print("\nResolución de custid duplicados:")
print(f"  - Total de custid duplicados detectados: {n_ids_duplicados} IDs ({n_filas_en_duplicados} filas)")
print(
    f"  - Regla A (retained contradictorio -> eliminar todas sus filas): "
    f"{n_ids_contradictorios} IDs, {n_filas_eliminadas_contradictorios} filas eliminadas "
    f"({', '.join(ids_contradictorios)})"
)
print(
    f"  - Regla B (retained coincidente -> conservar created más reciente): "
    f"{n_ids_coincidentes} IDs ({n_filas_involucradas_coincidentes} filas involucradas), "
    f"{n_filas_conservadas_coincidentes} filas conservadas, "
    f"{n_filas_eliminadas_coincidentes} filas eliminadas ({', '.join(ids_coincidentes)})"
)
print(
    f"  - Filas totales eliminadas: {n_filas_eliminadas_total} | "
    f"Filas resultantes: {n_filas_tras_dedup:,} (100% custid únicos)"
)

# =========================================================================
# 4. Construcción de variable objetivo e ingeniería de variables temporales
# =========================================================================
# Variable objetivo: 1 = fuga (churn), 0 = retenido
df_saneado[VARIABLE_OBJETIVO] = (1 - df_saneado["retained"]).astype("int64")

max_created_observado = df_saneado["created"].max()
assert max_created_observado == FECHA_REFERENCIA, (
    f"El último alta observado ({max_created_observado.date()}) difiere de "
    f"FECHA_REFERENCIA ({FECHA_REFERENCIA.date()})."
)

# Antigüedad de cuenta respecto a la fecha fija de corte (2018-01-16)
df_saneado["antiguedad_dias"] = (FECHA_REFERENCIA - df_saneado["created"]).dt.days.astype("float64")
n_nan_antiguedad = int(df_saneado["antiguedad_dias"].isna().sum())

# Días desde el alta hasta la primera compra; recortar negativos a 0 por ruido de captura
dias_1a_bruto = (df_saneado["firstorder"] - df_saneado["created"]).dt.days.astype("float64")
n_recortados_negativos = int((dias_1a_bruto < 0).sum())
df_saneado["dias_a_1a_compra"] = dias_1a_bruto.clip(lower=0.0)
n_nan_dias_1a_compra = int(df_saneado["dias_a_1a_compra"].isna().sum())

n_fuga = int(df_saneado[VARIABLE_OBJETIVO].sum())
n_retenidos = n_filas_tras_dedup - n_fuga
tasa_fuga_pct = (n_fuga / n_filas_tras_dedup) * 100.0

print("\nVariables derivadas y objetivo:")
print(f"  - Constante FECHA_REFERENCIA: {FECHA_REFERENCIA.date()} (coincide con max(created))")
print(f"  - antiguedad_dias: NaN={n_nan_antiguedad}, min={df_saneado['antiguedad_dias'].min():.0f}, max={df_saneado['antiguedad_dias'].max():.0f}")
print(
    f"  - dias_a_1a_compra: negativos recortados a 0={n_recortados_negativos}, "
    f"NaN conservados={n_nan_dias_1a_compra}, min={df_saneado['dias_a_1a_compra'].min():.0f}, "
    f"max={df_saneado['dias_a_1a_compra'].max():.0f}"
)
print(
    f"  - Distribución churn: fuga (1)={n_fuga:,} ({tasa_fuga_pct:.2f}%), "
    f"retenido (0)={n_retenidos:,} ({100.0 - tasa_fuga_pct:.2f}%)"
)

# =========================================================================
# 5. Selección y tipado de la matriz final de modelado
# =========================================================================
df_matriz = df_saneado[COLUMNAS_MATRIZ].copy()

for col in VARS_NUMERICAS:
    df_matriz[col] = df_matriz[col].astype("float64")
for col in VARS_BINARIAS + [VARIABLE_OBJETIVO]:
    df_matriz[col] = df_matriz[col].astype("int64")
for col in VARS_NOMINALES:
    df_matriz[col] = df_matriz[col].astype(str)

ruta_parquet = RUTA_DATOS_PROCESADOS / "matriz_modelado.parquet"
df_matriz.to_parquet(ruta_parquet, index=False)

# Verificación inmediata de lectura desde Parquet
df_verif = pd.read_parquet(ruta_parquet)
assert df_verif.shape == df_matriz.shape, "Discrepancia de dimensiones al releer el archivo Parquet."

# =========================================================================
# 6. Exportación de inventarios y reportes de saneamiento (CSV UTF-8 BOM)
# =========================================================================
inventario_filas = [
    {
        "variable_original": "custid",
        "destino": "excluida",
        "motivo": "identificador",
        "variable_en_matriz": "N/A",
        "rol_en_matriz": "Excluida",
        "detalle": "Identificador alfanumérico de cliente; se usa únicamente para deduplicación previa.",
    },
    {
        "variable_original": "retained",
        "destino": "derivada",
        "motivo": "reemplazada por derivada",
        "variable_en_matriz": "churn",
        "rol_en_matriz": "Objetivo (clase positiva = 1)",
        "detalle": "Transformada mediante churn = 1 - retained para modelar la fuga.",
    },
    {
        "variable_original": "created",
        "destino": "derivada",
        "motivo": "reemplazada por derivada",
        "variable_en_matriz": "antiguedad_dias; dias_a_1a_compra",
        "rol_en_matriz": "Numérica derivada",
        "detalle": "Fecha de alta usada con fecha fija 2018-01-16 y con firstorder.",
    },
    {
        "variable_original": "firstorder",
        "destino": "derivada",
        "motivo": "reemplazada por derivada",
        "variable_en_matriz": "dias_a_1a_compra",
        "rol_en_matriz": "Numérica derivada",
        "detalle": "Centinelas '1/0/00' y '1/1/04' convertidos a NaN; negativos recortados a 0.",
    },
    {
        "variable_original": "lastorder",
        "destino": "excluida",
        "motivo": "fuga de información",
        "variable_en_matriz": "N/A",
        "rol_en_matriz": "Excluida",
        "detalle": "Fuga temporal directa sobre la última actividad posterior al periodo de observación.",
    },
    {
        "variable_original": "numberofemails",
        "destino": "excluida",
        "motivo": "fuga de información",
        "variable_en_matriz": "N/A",
        "rol_en_matriz": "Excluida",
        "detalle": "Exposición a campañas asociada mecánicamente a la retención (0 correos = 0% retención).",
    },
    {
        "variable_original": "emailopentate",
        "destino": "excluida",
        "motivo": "fuga de información",
        "variable_en_matriz": "N/A",
        "rol_en_matriz": "Excluida",
        "detalle": "Tasa dependiente de numberofemails y del estado de actividad del cliente.",
    },
    {
        "variable_original": "emailclickrate",
        "destino": "excluida",
        "motivo": "fuga de información",
        "variable_en_matriz": "N/A",
        "rol_en_matriz": "Excluida",
        "detalle": "Tasa dependiente de numberofemails y del estado de actividad del cliente.",
    },
    {
        "variable_original": "avgordersize",
        "destino": "incluida",
        "motivo": "sin fuga (conservada en matriz)",
        "variable_en_matriz": "avgordersize",
        "rol_en_matriz": "Numérica",
        "detalle": "Monto promedio por orden.",
    },
    {
        "variable_original": "orderfrequency",
        "destino": "incluida",
        "motivo": "sin fuga (conservada en matriz)",
        "variable_en_matriz": "orderfrequency",
        "rol_en_matriz": "Numérica",
        "detalle": "Frecuencia promedio de órdenes.",
    },
    {
        "variable_original": "paperlesscommunication",
        "destino": "incluida",
        "motivo": "sin fuga (conservada en matriz)",
        "variable_en_matriz": "paperlesscommunication",
        "rol_en_matriz": "Binaria",
        "detalle": "Preferencia de comunicación sin papel (0/1).",
    },
    {
        "variable_original": "automaticrefill",
        "destino": "incluida",
        "motivo": "sin fuga (conservada en matriz)",
        "variable_en_matriz": "automaticrefill",
        "rol_en_matriz": "Binaria",
        "detalle": "Suscripción a recarga automática (0/1).",
    },
    {
        "variable_original": "doorstepdelivery",
        "destino": "incluida",
        "motivo": "sin fuga (conservada en matriz)",
        "variable_en_matriz": "doorstepdelivery",
        "rol_en_matriz": "Binaria",
        "detalle": "Entrega a domicilio habilitada (0/1).",
    },
    {
        "variable_original": "favoriteday",
        "destino": "incluida",
        "motivo": "sin fuga (conservada en matriz)",
        "variable_en_matriz": "favoriteday",
        "rol_en_matriz": "Nominal",
        "detalle": "Día preferido de compra.",
    },
    {
        "variable_original": "city",
        "destino": "incluida",
        "motivo": "sin fuga (conservada en matriz)",
        "variable_en_matriz": "city",
        "rol_en_matriz": "Nominal",
        "detalle": "Ciudad del cliente (TGU, SAP, CBA, CHT).",
    },
]

df_inventario = pd.DataFrame(inventario_filas)
ruta_inventario = RUTA_REPORTES / "06_inventario_variables.csv"
df_inventario.to_csv(ruta_inventario, index=False, encoding="utf-8-sig")

registros_saneamiento = [
    {"etapa": "Lectura inicial", "concepto": "Filas leídas de Training_data.csv", "conteo": n_filas_inicial, "detalle": f"{n_columnas_inicial} columnas"},
    {"etapa": "Lectura inicial", "concepto": "custid únicos iniciales", "conteo": n_ids_unicos_inicial, "detalle": "Incluye 11 IDs repetidos"},
    {"etapa": "Centinelas fecha", "concepto": "created: centinelas '1/0/00' a NaN", "conteo": conteos_centinelas["created"]["centinela_1_0_00"], "detalle": "Total NaN en created = " + str(conteos_centinelas["created"]["total_nan"])},
    {"etapa": "Centinelas fecha", "concepto": "created: centinelas '1/1/04' a NaN", "conteo": conteos_centinelas["created"]["centinela_1_1_04"], "detalle": "Total NaN en created = " + str(conteos_centinelas["created"]["total_nan"])},
    {"etapa": "Centinelas fecha", "concepto": "firstorder: centinelas '1/0/00' a NaN", "conteo": conteos_centinelas["firstorder"]["centinela_1_0_00"], "detalle": "Total NaN en firstorder = " + str(conteos_centinelas["firstorder"]["total_nan"])},
    {"etapa": "Centinelas fecha", "concepto": "firstorder: centinelas '1/1/04' a NaN", "conteo": conteos_centinelas["firstorder"]["centinela_1_1_04"], "detalle": "Total NaN en firstorder = " + str(conteos_centinelas["firstorder"]["total_nan"])},
    {"etapa": "Centinelas fecha", "concepto": "lastorder: centinelas '1/0/00' a NaN", "conteo": conteos_centinelas["lastorder"]["centinela_1_0_00"], "detalle": "Total NaN en lastorder = " + str(conteos_centinelas["lastorder"]["total_nan"])},
    {"etapa": "Centinelas fecha", "concepto": "lastorder: centinelas '1/1/04' a NaN", "conteo": conteos_centinelas["lastorder"]["centinela_1_1_04"], "detalle": "Total NaN en lastorder = " + str(conteos_centinelas["lastorder"]["total_nan"])},
    {"etapa": "Deduplicación custid", "concepto": "IDs duplicados detectados", "conteo": n_ids_duplicados, "detalle": f"{n_filas_en_duplicados} filas involucradas"},
    {"etapa": "Deduplicación custid", "concepto": "IDs con retained contradictorio (eliminados completos)", "conteo": n_ids_contradictorios, "detalle": ", ".join(ids_contradictorios)},
    {"etapa": "Deduplicación custid", "concepto": "Filas eliminadas por retained contradictorio", "conteo": n_filas_eliminadas_contradictorios, "detalle": "Regla: historias incompatibles"},
    {"etapa": "Deduplicación custid", "concepto": "IDs con retained coincidente (conserva created más reciente)", "conteo": n_ids_coincidentes, "detalle": ", ".join(ids_coincidentes)},
    {"etapa": "Deduplicación custid", "concepto": "Filas conservadas de IDs coincidentes", "conteo": n_filas_conservadas_coincidentes, "detalle": f"De {n_filas_involucradas_coincidentes} filas involucradas"},
    {"etapa": "Deduplicación custid", "concepto": "Filas eliminadas por deduplicación de IDs coincidentes", "conteo": n_filas_eliminadas_coincidentes, "detalle": "Regla: conservar registro con created más reciente"},
    {"etapa": "Deduplicación custid", "concepto": "Total filas eliminadas en deduplicación", "conteo": n_filas_eliminadas_total, "detalle": "Regla A + Regla B"},
    {"etapa": "Deduplicación custid", "concepto": "Filas tras deduplicación", "conteo": n_filas_tras_dedup, "detalle": "100% custid únicos"},
    {"etapa": "Ingeniería temporal", "concepto": "antiguedad_dias: valores NaN", "conteo": n_nan_antiguedad, "detalle": f"Referencia fija: {FECHA_REFERENCIA.date()}"},
    {"etapa": "Ingeniería temporal", "concepto": "dias_a_1a_compra: valores negativos recortados a 0", "conteo": n_recortados_negativos, "detalle": "Ruido de captura: firstorder < created"},
    {"etapa": "Ingeniería temporal", "concepto": "dias_a_1a_compra: valores NaN tras recorte", "conteo": n_nan_dias_1a_compra, "detalle": "Provenientes de centinelas en firstorder"},
    {"etapa": "Matriz final", "concepto": "Filas en matriz_modelado.parquet", "conteo": int(df_matriz.shape[0]), "detalle": f"{df_matriz.shape[1]} columnas (9 predictoras + churn)"},
    {"etapa": "Matriz final", "concepto": "Registros con churn = 1 (fuga)", "conteo": n_fuga, "detalle": f"{tasa_fuga_pct:.4f}%"},
    {"etapa": "Matriz final", "concepto": "Registros con churn = 0 (retenido)", "conteo": n_retenidos, "detalle": f"{100.0 - tasa_fuga_pct:.4f}%"},
]

df_saneamiento = pd.DataFrame(registros_saneamiento)
ruta_saneamiento = RUTA_REPORTES / "06_saneamiento.csv"
df_saneamiento.to_csv(ruta_saneamiento, index=False, encoding="utf-8-sig")

print("\nExportaciones generadas:")
print(f"  - Inventario de variables: {ruta_inventario}")
print(f"  - Reporte de saneamiento:  {ruta_saneamiento}")
print(f"  - Matriz de modelado:      {ruta_parquet} ({df_verif.shape[0]:,} x {df_verif.shape[1]})")
print("=" * 84)
