"""Tablero institucional UNITEC para auditoría de datos, supuestos e inteligencia del modelo (AN74202)."""

from pathlib import Path
import re
import sys
import unicodedata
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Configuración inicial de la página (primer comando de Streamlit)
st.set_page_config(
    page_title="UNITEC | Tablero de Retención",
    layout="wide",
)

# Asegurar importación del módulo de estilo institucional
RAIZ_PROYECTO = Path(__file__).resolve().parent
RUTA_SCRIPTS = RAIZ_PROYECTO / "scripts"
if str(RUTA_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(RUTA_SCRIPTS))

from estilo_unitec import AZUL, CIAN, layout_plotly
from supuestos_economicos import (
    CAPACIDAD,
    COMPRAS_OFERTA,
    COSTO_CONTACTO,
    DESCUENTO_PROPORCIONAL,
    EFICACIA_RETENCION,
    HORIZONTE_ANIOS,
    MARGEN,
    OFERTA_FIJA,
    TASA_DESCUENTO,
    UMBRAL_ECONOMICO,
)

RUTA_REPORTES = RAIZ_PROYECTO / "reportes"
RUTA_CARTERA = RAIZ_PROYECTO / "datos" / "cartera_valorada.parquet"
CONFIG_PLOTLY = {"toImageButtonOptions": {"format": "png", "scale": 3}}


def tabla_html(df: pd.DataFrame, max_filas: int | None = None, precision: int = 4) -> None:
    """Renderiza un DataFrame como tabla HTML institucional (#002D72 encabezado, texto blanco)."""
    if df is None or len(df) == 0:
        st.info("Sin datos para mostrar.")
        return
    df_vis = df.head(max_filas).copy() if max_filas is not None else df.copy()
    for col in df_vis.select_dtypes(include=["float", "float32", "float64"]).columns:
        df_vis[col] = df_vis[col].map(lambda x: "" if pd.isna(x) else f"{x:,.{precision}f}".rstrip("0").rstrip("."))
    html_tabla = df_vis.to_html(index=False, escape=True, border=0)
    estilo = f"""
    <style>
    .unitec-tabla-wrap {{
        max-height: 440px;
        overflow-y: auto;
        overflow-x: auto;
        border: 1px solid #D0DAE8;
        border-radius: 6px;
        background: #FFFFFF;
        margin-bottom: 1rem;
    }}
    .unitec-tabla-wrap table {{
        width: 100%;
        border-collapse: collapse;
        background: #FFFFFF;
        color: {AZUL};
        font-size: 14px;
    }}
    .unitec-tabla-wrap thead th {{
        position: sticky;
        top: 0;
        background-color: {AZUL};
        color: #FFFFFF;
        font-weight: 700;
        text-align: left;
        padding: 10px 12px;
        border-bottom: 2px solid {CIAN};
        white-space: nowrap;
    }}
    .unitec-tabla-wrap tbody td {{
        padding: 8px 12px;
        border-bottom: 1px solid #E6ECF5;
        color: {AZUL};
        background: #FFFFFF;
        vertical-align: top;
        white-space: normal;
        word-wrap: break-word;
    }}
    .unitec-tabla-wrap tbody tr:nth-child(even) td {{
        background: #F7FAFF;
    }}
    </style>
    <div class="unitec-tabla-wrap">{html_tabla}</div>
    """
    html_compacto = " ".join(l.strip() for l in estilo.splitlines())
    st.markdown(html_compacto, unsafe_allow_html=True)


@st.cache_data
def cargar_cartera_valorada() -> pd.DataFrame | None:
    """Carga datos/cartera_valorada.parquet con caché para el simulador de ROI."""
    if not RUTA_CARTERA.exists():
        return None
    return pd.read_parquet(RUTA_CARTERA)


@st.cache_data
def cargar_csv(nombre_archivo: str) -> pd.DataFrame | None:
    """Carga una tabla CSV desde reportes/ con caché de Streamlit; devuelve None si no existe."""
    ruta = RUTA_REPORTES / nombre_archivo
    if not ruta.exists():
        return None
    return pd.read_csv(ruta, encoding="utf-8-sig")


@st.cache_data
def cargar_imagen_bytes(ruta_relativa: str) -> bytes | None:
    """Carga una figura PNG desde reportes/ en bytes con caché; devuelve None si no existe."""
    ruta = RUTA_REPORTES / ruta_relativa
    if not ruta.exists():
        return None
    return ruta.read_bytes()


# =========================================================================
# Utilidades de lectura para la Vista 2 (solo CSV y PNG de reportes/)
# =========================================================================
CARPETAS_FIGURAS_AV2 = ["figuras/avance2", "figuras", "."]
GRIS_UNITEC = "#8A97AB"
CELESTE_UNITEC = "#5B7DB1"
MARCAS_DE = ("std", "_de_", "desv", "_sd_")


def csv_opcional(nombre_archivo: str):
    """Lee un CSV de reportes/ si existe; si no, devuelve None (sin detener el tablero)."""
    if not (RUTA_REPORTES / nombre_archivo).exists():
        return None
    return cargar_csv(nombre_archivo)


def buscar_figura(patron: str):
    """Ruta relativa (desde reportes/) del primer PNG cuyo nombre coincide con el patrón."""
    rx = re.compile(patron, re.IGNORECASE)
    for carpeta in CARPETAS_FIGURAS_AV2:
        ruta_carpeta = RUTA_REPORTES / carpeta
        if ruta_carpeta.exists():
            for png in sorted(ruta_carpeta.glob("*.png")):
                if rx.search(png.stem):
                    return png.relative_to(RUTA_REPORTES).as_posix()
    return None


def mostrar_figura(patron: str, pie: str) -> bool:
    """Muestra un PNG de reportes/figuras/avance2/ o un aviso si no existe."""
    ruta_rel = buscar_figura(patron)
    if ruta_rel is None:
        st.info(f"No se encontró la figura «{pie}» en reportes/figuras/avance2/.")
        return False
    st.image(cargar_imagen_bytes(ruta_rel), caption=pie, width="stretch")
    return True


def normalizar_nombre(texto) -> str:
    t = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode().lower()
    return "_" + re.sub(r"[^a-z0-9]+", "_", t).strip("_") + "_"


def buscar_columna(df, incluir, excluir=()):
    """Primera columna cuyo nombre contiene todas las palabras de 'incluir' y ninguna de 'excluir'."""
    if df is None:
        return None
    for c in df.columns:
        n = normalizar_nombre(c)
        if all(p in n for p in incluir) and not any(p in n for p in excluir):
            return c
    return None


def valor_y_de(v):
    """Convierte '0.7324 ± 0.0039' o 0.7324 en (media, desviación)."""
    if isinstance(v, str) and "±" in v:
        a, b = v.split("±", 1)
        return float(a), float(b)
    try:
        return float(v), None
    except (TypeError, ValueError):
        return None, None


def fila_con_texto(df, texto):
    col = df.columns[0]
    m = df[df[col].astype(str).str.lower().str.contains(texto.lower(), regex=False)]
    return m.iloc[0] if len(m) else None


def fila_ganador(df):
    """Fila del ganador (Gradient Boosting) o, si no se identifica, la de mayor AUC-ROC."""
    nombres = df[df.columns[0]].astype(str).str.lower()
    m = df[nombres.str.contains("gradient|hist|boost")]
    if len(m):
        return m.iloc[0]
    c_auc = buscar_columna(df, ["auc"], ("_pr_", "_ap_"))
    sin_base = df[~nombres.str.contains("trivial|base")]
    return sin_base.loc[pd.to_numeric(sin_base[c_auc], errors="coerce").idxmax()] if c_auc else df.iloc[0]


# =========================================================================
# Persistencia reactiva (Cloud Firestore) y modelo congelado para el evaluador
# =========================================================================
RUTA_CREDENCIALES = RAIZ_PROYECTO / "credenciales" / "CREDENCIALES.json"
RUTA_MODELO = RAIZ_PROYECTO / "modelos" / "pipeline_campeon_v1.joblib"


@st.cache_resource
def cliente_firestore():
    """Cliente de Firestore: usa st.secrets['firebase'] (nube) o credenciales/CREDENCIALES.json (local)."""
    import firebase_admin
    from firebase_admin import credentials, firestore

    if not firebase_admin._apps:
        cred_info = None
        try:
            if "firebase" in st.secrets:
                cred_info = dict(st.secrets["firebase"])
        except Exception:
            cred_info = None

        if cred_info is not None:
            cred = credentials.Certificate(cred_info)
        elif RUTA_CREDENCIALES.exists():
            cred = credentials.Certificate(str(RUTA_CREDENCIALES))
        else:
            raise FileNotFoundError("No se encontraron credenciales de Firebase.")
        firebase_admin.initialize_app(cred)
    return firestore.client()


def _respaldo_csv_coleccion(nombre: str):
    """Construye respaldo local desde reportes/ cuando Firestore no está disponible."""
    if nombre == "auditoria_modelos":
        docs = []
        imp = csv_opcional("18_importancia.csv")
        hip = csv_opcional("18_hipotesis.csv")
        fuga = csv_opcional("18_auditoria_fuga.csv")
        if imp is not None or hip is not None or fuga is not None:
            docs.append(("avance3_explicabilidad", {
                "top5_importancia": imp.head(5).to_dict("records") if imp is not None else [],
                "veredicto_hipotesis": hip.to_dict("records") if hip is not None else [],
                "auditoria_fuga": fuga.to_dict("records") if fuga is not None else [],
            }))
        tab2 = csv_opcional("19_monetizacion_resumen.csv")
        tab3 = csv_opcional("20_roi_estrategias.csv")
        sens = csv_opcional("20_sensibilidad.csv")
        sup = csv_opcional("supuestos_avance3.csv")
        if tab2 is not None or tab3 is not None:
            docs.append(("avance3_economia", {
                "indicadores_tabla2": tab2.to_dict("records") if tab2 is not None else [],
                "estrategias_tabla3": tab3.to_dict("records") if tab3 is not None else [],
                "sensibilidad": sens.to_dict("records") if sens is not None else [],
                "supuestos": sup.to_dict("records") if sup is not None else [],
            }))
        seg = csv_opcional("21_resumen_segmentos.csv")
        tac = csv_opcional("21_resumen_tacticas.csv")
        if seg is not None or tac is not None:
            docs.append(("avance3_prescripcion", {
                "resumen_segmentos": seg.to_dict("records") if seg is not None else [],
                "resumen_tacticas": tac.to_dict("records") if tac is not None else [],
            }))
        umb = csv_opcional("27_evaluacion_umbrales_prueba.csv")
        svm = csv_opcional("26_rejilla_svm.csv")
        if umb is not None or svm is not None:
            docs.append(("avance3_umbral_economico", {
                "evaluacion_prueba_tabla_a2": umb.to_dict("records") if umb is not None else [],
                "rejilla_svm": svm.to_dict("records") if svm is not None else [],
            }))
        return docs if docs else None
    if nombre == "alertas_retencion":
        df_p = csv_opcional("21_prescripcion_por_cliente.csv")
        if df_p is None:
            return None
        sub = df_p[df_p["tactica"].isin(["Retener", "Reactivar"])]
        return [(str(r["custid"]), r.to_dict()) for _, r in sub.iterrows()]
    if nombre == "predicciones_ciegas":
        return []
    return None


@st.cache_data(ttl=600, show_spinner=False)
def leer_coleccion(nombre: str):
    """Lee una colección de Firestore (ttl=600 s); si falla, usa respaldo CSV de reportes/."""
    try:
        docs = cliente_firestore().collection(nombre).stream()
        return [(d.id, d.to_dict()) for d in docs], None
    except Exception:
        respaldo = _respaldo_csv_coleccion(nombre)
        return respaldo, "Modo respaldo sin red"


def registrar_simulacion(datos: dict):
    """Guarda una simulación del evaluador (perfil hipotético, no un cliente real)."""
    try:
        cliente_firestore().collection("auditoria_simulaciones").add(datos)
        return True, None
    except Exception as error:
        return False, f"{type(error).__name__}: {error}"


@st.cache_resource
def cargar_campeon():
    """Carga el pipeline congelado mediante cargar_modelo_congelado() (solo predice; no reentrena)."""
    from carga_modelo import cargar_modelo_congelado

    modelo, categorias = cargar_modelo_congelado()
    metadatos = dict(getattr(modelo, "metadatos_", {}))
    metadatos["categorias_conocidas"] = categorias
    return modelo, metadatos


# =========================================================================
# Barra lateral institucional y selector de vista
# =========================================================================
with st.sidebar:
    st.markdown(f"<h2 style='color:{AZUL}; margin-bottom:0;'>Maestría en Analítica de Negocios</h2>", unsafe_allow_html=True)
    st.markdown(f"<p style='color:{AZUL}; font-size:1.1rem; font-weight:bold;'>AN74202</p>", unsafe_allow_html=True)
    st.divider()
    vista_activa = st.radio(
        "Vistas del tablero",
        options=[
            "Vista 1 · Auditoría y supuestos",
            "Vista 2 · Inteligencia del modelo (Avance 2)",
            "Vista 3 · Predicción ciega (defensa)",
        ],
    )

# =========================================================================
# Vista 1: Auditoría y supuestos estadísticos
# =========================================================================
if vista_activa == "Vista 1 · Auditoría y supuestos":
    st.title("Auditoría forense y verificación de supuestos estadísticos")

    df_auditoria = cargar_csv("01_auditoria_forense_inicial.csv")
    df_diccionario = cargar_csv("01_diccionario_datos.csv")
    df_duplicados = cargar_csv("01b_custid_duplicados.csv")

    if df_auditoria is None or df_diccionario is None or df_duplicados is None:
        st.warning("Faltan archivos de auditoría en reportes/ para mostrar la Vista 1.")
        st.stop()

    # Indicadores ejecutivos superiores leídos desde los reportes
    n_registros = int(
        df_auditoria.loc[df_auditoria["hallazgo"] == "Total de registros", "conteo"].iloc[0]
    )
    n_variables = int(
        df_auditoria.loc[df_auditoria["hallazgo"] == "Total de variables", "conteo"].iloc[0]
    )
    n_nulos_ocultos = int(
        df_auditoria.loc[df_auditoria["categoria"] == "Nulos ocultos", "conteo"].sum()
    )
    n_ids_dup = int(
        df_auditoria.loc[
            df_auditoria["hallazgo"] == "custid repetidos (IDs distintos)", "conteo"
        ].iloc[0]
    )

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Registros auditados", f"{n_registros:,}")
    col_m2.metric("Variables originales", f"{n_variables}")
    col_m3.metric("Nulos ocultos (fechas)", f"{n_nulos_ocultos}")
    col_m4.metric("custid duplicados (IDs)", f"{n_ids_dup}")

    tab_fase1, tab_norm, tab_tukey, tab_homo = st.tabs(
        [
            "Fase I · Auditoría forense",
            "Fase II-III · Normalidad",
            "Fase II-III · Outliers (Tukey)",
            "Fase II-III · Homocedasticidad e Independencia",
        ]
    )

    # ---------------------------------------------------------------------
    # Pestaña 1: Fase I (diccionario, duplicados, nulos ocultos, fuga)
    # ---------------------------------------------------------------------
    with tab_fase1:
        st.subheader("Diccionario de datos")
        st.dataframe(df_diccionario, width="stretch", hide_index=True)

        st.subheader("Nulos ocultos y matriz de nulidad")
        df_nulos = df_auditoria[
            df_auditoria["categoria"].isin(["Nulos explícitos", "Nulos ocultos"])
        ]
        st.dataframe(df_nulos, width="stretch", hide_index=True)
        st.image(
            cargar_imagen_bytes("figuras/01_matriz_nulidad.png"),
            caption="Matriz de nulidad (nulos explícitos y ocultos convertidos a NaN)",
            width="stretch",
        )

        st.subheader("Duplicados detectados")
        df_dup_resumen = df_auditoria[df_auditoria["categoria"] == "Duplicados"]
        st.dataframe(df_dup_resumen, width="stretch", hide_index=True)
        st.markdown("**Detalle de filas con `custid` repetido (`01b_custid_duplicados.csv`)**")
        st.dataframe(df_duplicados, width="stretch", hide_index=True)

        st.subheader("Inventario de fuga de datos y ruido estructural")
        df_fuga = df_diccionario[
            ["nombre", "escala_stevens", "pct_perdida", "tratamiento_previsto", "veredicto_fuga"]
        ]
        st.dataframe(df_fuga, width="stretch", hide_index=True)
        df_ruido = df_auditoria[
            df_auditoria["categoria"].isin(["Ruido estructural", "Ceros (escala de razón)"])
        ]
        st.dataframe(df_ruido, width="stretch", hide_index=True)

    # ---------------------------------------------------------------------
    # Pestaña 2: Fase II-III Normalidad (tabla y Q-Q PNG)
    # ---------------------------------------------------------------------
    with tab_norm:
        df_normalidad = cargar_csv("02_normalidad.csv")
        st.subheader("Pruebas de normalidad: D'Agostino-Pearson (n=29,820) y Shapiro-Wilk (n=5,000)")
        st.dataframe(df_normalidad, width="stretch", hide_index=True)

        st.subheader("Gráficos Q-Q individuales")
        variables_norm = df_normalidad["variable"].tolist()
        for idx in range(0, len(variables_norm), 2):
            cols_qq = st.columns(2)
            for offset, col_ui in enumerate(cols_qq):
                pos = idx + offset
                if pos < len(variables_norm):
                    var_nombre = variables_norm[pos]
                    with col_ui:
                        st.image(
                            cargar_imagen_bytes(f"figuras/02_qq_{var_nombre}.png"),
                            caption=f"Gráfico Q-Q: {var_nombre}",
                            width="stretch",
                        )

    # ---------------------------------------------------------------------
    # Pestaña 3: Fase II-III Outliers (tabla y boxplots Plotly)
    # ---------------------------------------------------------------------
    with tab_tukey:
        df_outliers = cargar_csv("03_outliers_tukey.csv")
        st.subheader("Cercos de Tukey (1.5·IQR y 3.0·IQR) y retención asociada")
        st.dataframe(df_outliers, width="stretch", hide_index=True)

        # Gráfico resumen en Plotly del porcentaje de outliers por variable
        fig_pct_out = go.Figure(
            data=[
                go.Bar(
                    x=df_outliers["variable"],
                    y=df_outliers["pct_outliers_totales"],
                    marker_color=AZUL,
                    text=df_outliers["pct_outliers_totales"].map(lambda v: f"{v:.2f}%"),
                    textposition="outside",
                    name="% Outliers (>1.5·IQR)",
                )
            ]
        )
        fig_pct_out.update_layout(
            title="Porcentaje de outliers totales por variable (criterio 1.5·IQR)",
            xaxis_title="Variable",
            yaxis_title="Porcentaje de outliers (%)",
            height=460,
        )
        layout_plotly(fig_pct_out)
        st.plotly_chart(fig_pct_out, width="stretch", theme=None, config=CONFIG_PLOTLY)

        st.subheader("Diagramas de caja horizontales (Plotly, cuartiles y cercos precalculados)")
        for _, fila_box in df_outliers.iterrows():
            var_box = str(fila_box["variable"])
            fig_box = go.Figure(
                go.Box(
                    y=[var_box],
                    q1=[float(fila_box["q1"])],
                    median=[float(fila_box["mediana"])],
                    q3=[float(fila_box["q3"])],
                    lowerfence=[float(fila_box["cerco_inferior_1_5"])],
                    upperfence=[float(fila_box["cerco_superior_1_5"])],
                    orientation="h",
                    name=var_box,
                    marker_color=AZUL,
                    line_color=AZUL,
                    fillcolor="rgba(0, 45, 114, 0.20)",
                )
            )
            fig_box.update_layout(
                title=(
                    f"Boxplot Tukey: {var_box} "
                    f"(outliers={int(fila_box['n_outliers_totales']):,}; "
                    f"{float(fila_box['pct_outliers_totales']):.2f}%)"
                ),
                xaxis_title=var_box,
                showlegend=False,
                height=300,
            )
            layout_plotly(fig_box)
            st.plotly_chart(fig_box, width="stretch", theme=None, config=CONFIG_PLOTLY)

    # ---------------------------------------------------------------------
    # Pestaña 4: Homocedasticidad, Independencia y Multicolinealidad
    # ---------------------------------------------------------------------
    with tab_homo:
        df_homo = cargar_csv("04_homocedasticidad.csv")
        df_indep = cargar_csv("04_independencia.csv")
        df_vif = cargar_csv("04_vif.csv")

        st.subheader("Pruebas de homocedasticidad (Levene con mediana y Bartlett)")
        filtro_agrup = st.selectbox(
            "Filtrar agrupación",
            options=["Todas", "retained", "city"],
        )
        df_homo_vista = (
            df_homo
            if filtro_agrup == "Todas"
            else df_homo[df_homo["agrupacion"] == filtro_agrup]
        )
        st.dataframe(df_homo_vista, width="stretch", hide_index=True)

        # Gráfico Plotly de razón de varianzas
        fig_razon = go.Figure()
        for agrup_nombre, color_barra in [("retained", AZUL), ("city", "#5B7DB1")]:
            sub_h = df_homo[df_homo["agrupacion"] == agrup_nombre]
            fig_razon.add_trace(
                go.Bar(
                    x=sub_h["variable"],
                    y=sub_h["razon_varianzas"],
                    name=f"Agrupación: {agrup_nombre}",
                    marker_color=color_barra,
                )
            )
        fig_razon.update_layout(
            title="Razón de varianzas (máx/mín) por variable y agrupación",
            xaxis_title="Variable",
            yaxis_title="Razón de varianzas",
            barmode="group",
            height=460,
        )
        layout_plotly(fig_razon)
        st.plotly_chart(fig_razon, width="stretch", theme=None, config=CONFIG_PLOTLY)

        st.subheader("Independencia de residuos (Durbin-Watson y ACF)")
        st.dataframe(df_indep, width="stretch", hide_index=True)
        st.image(
            cargar_imagen_bytes("figuras/04_acf_residuos.png"),
            caption="Función de autocorrelación (ACF) de residuos en orden original",
            width="stretch",
        )

        st.subheader("Multicolinealidad (VIF frente a umbral = 5.0)")
        st.dataframe(df_vif, width="stretch", hide_index=True)

        fig_vif = go.Figure(
            go.Bar(
                x=df_vif["variable"],
                y=df_vif["vif"],
                marker_color=AZUL,
                text=df_vif["vif"].map(lambda v: f"{v:.2f}"),
                textposition="outside",
                name="VIF",
            )
        )
        fig_vif.add_hline(
            y=5.0,
            line_dash="dash",
            line_color="#4A4A4A",
            annotation_text="Umbral VIF = 5.0",
        )
        fig_vif.update_layout(
            title="Factor de Inflación de la Varianza (VIF)",
            xaxis_title="Variable",
            yaxis_title="VIF",
            yaxis_range=[0, 5.8],
            height=440,
        )
        layout_plotly(fig_vif)
        st.plotly_chart(fig_vif, width="stretch", theme=None, config=CONFIG_PLOTLY)


# =========================================================================
# Vista 2: Inteligencia del modelo (Avance 2)
# Solo lee CSV y PNG de reportes/ (con caché); no recalcula ni reentrena.
# =========================================================================
elif vista_activa == "Vista 2 · Inteligencia del modelo (Avance 2)":
    st.title("Inteligencia del modelo: ingeniería, torneo, tribunal y calibración")

    df_escalas = csv_opcional("07_auditoria_escalas.csv")
    df_torneo = csv_opcional("08_torneo_cv.csv")
    df_tribunal = csv_opcional("10_tribunal_metricas.csv")
    df_importancia = csv_opcional("10_importancia.csv")
    df_calibracion = csv_opcional("11_calibracion.csv")
    df_costos = csv_opcional("11_costos.csv")

    # Indicadores ejecutivos superiores leídos desde los reportes
    fila_op = fila_con_texto(df_calibracion, "operativo") if df_calibracion is not None else None
    fila_cal_050 = fila_con_texto(df_calibracion, "sin calibrar") if df_calibracion is not None else None
    fila_cv_gan = fila_ganador(df_torneo) if df_torneo is not None else None
    col_auc_cv = buscar_columna(df_torneo, ["auc"], ("train", "entren", "_pr_", "_ap_") + MARCAS_DE)

    col_k1, col_k2, col_k3, col_k4 = st.columns(4)
    if fila_cv_gan is not None:
        col_k1.metric("Modelo campeón", str(fila_cv_gan[df_torneo.columns[0]]))
        if col_auc_cv:
            col_k2.metric("AUC-ROC de validación cruzada", f"{valor_y_de(fila_cv_gan[col_auc_cv])[0]:.4f}")
    if fila_op is not None:
        col_k3.metric("Umbral operativo (congelado)", f"{float(fila_op['umbral']):.4f}")
        col_k4.metric("Recall con umbral operativo", f"{float(fila_op['recall']):.4f}")

    fila_nada_global = fila_con_texto(df_costos, "nada") if df_costos is not None else None

    tab_ing, tab_torneo, tab_tribunal, tab_cal, tab_imp, tab_fin, tab_motores, tab_roi, tab_presc, tab_eval, tab_nube = st.tabs(
        [
            "Fase IV · Ingeniería de características",
            "Fase V · Torneo",
            "Fase V · Tribunal Final",
            "Fase V · Calibración y costos",
            "Fase V · Importancia de variables",
            "Caso financiero",
            "Motores del abandono",
            "Monetización y ROI",
            "Prescripción",
            "Evaluador de riesgo",
            "Auditoría en Firestore",
        ]
    )

    # ---------------------------------------------------------------------
    # Pestaña 1: Ingeniería de características
    # ---------------------------------------------------------------------
    with tab_ing:
        st.subheader("Transformaciones del pipeline (ajustadas solo con entrenamiento)")
        df_transf = pd.DataFrame(
            [
                ["avgordersize", "Numérica asimétrica (pisto)", "Imputación por mediana + log1p + Z-Score"],
                ["dias_a_1a_compra", "Numérica asimétrica (conducta)", "Imputación por mediana + log1p + Z-Score (negativos recortados a 0)"],
                ["orderfrequency", "Numérica con 61 % de ceros (conducta)", "Rangos a normal (QuantileTransformer) + Z-Score"],
                ["antiguedad_dias", "Numérica simétrica", "Z-Score (FECHA_REF = 2018-01-16)"],
                ["city", "Nominal (4 categorías)", "One-hot con drop='first' (referencia CBA)"],
                ["favoriteday", "Nominal (7 categorías)", "One-hot con drop='first' (referencia Friday)"],
                ["paperlesscommunication", "Binaria", "Sin transformar"],
                ["automaticrefill", "Binaria", "Sin transformar"],
                ["doorstepdelivery", "Binaria", "Sin transformar"],
            ],
            columns=["variable", "tipo", "transformacion"],
        )
        st.dataframe(df_transf, width="stretch", hide_index=True)

        st.subheader("Auditoría de escalas antes y después (07_auditoria_escalas.csv)")
        graficado_varianza = False
        if df_escalas is None:
            st.info("No se encontró reportes/07_auditoria_escalas.csv.")
        else:
            st.dataframe(df_escalas, width="stretch", hide_index=True)
            col_var = df_escalas.columns[0]
            col_antes = buscar_columna(df_escalas, ["aporte", "antes"]) or buscar_columna(df_escalas, ["varianza", "antes"])
            col_desp = buscar_columna(df_escalas, ["aporte", "despues"]) or buscar_columna(df_escalas, ["varianza", "despues"])
            col_momento = buscar_columna(df_escalas, ["momento"]) or buscar_columna(df_escalas, ["etapa"])
            col_aporte = buscar_columna(df_escalas, ["aporte"])
            serie_antes = serie_desp = None
            if col_antes and col_desp:
                variables_esc = df_escalas[col_var].astype(str).tolist()
                serie_antes = df_escalas[col_antes].astype(float).tolist()
                serie_desp = df_escalas[col_desp].astype(float).tolist()
            elif col_momento and col_aporte:  # formato largo: una fila por variable y momento
                pivote = df_escalas.pivot_table(index=col_var, columns=col_momento, values=col_aporte, aggfunc="first")
                k_antes = next((c for c in pivote.columns if "antes" in normalizar_nombre(c)), None)
                k_desp = next((c for c in pivote.columns if "despues" in normalizar_nombre(c)), None)
                if k_antes and k_desp:
                    variables_esc = pivote.index.astype(str).tolist()
                    serie_antes = pivote[k_antes].astype(float).tolist()
                    serie_desp = pivote[k_desp].astype(float).tolist()
            if serie_antes is not None:
                fig_var = go.Figure(
                    data=[
                        go.Bar(
                            x=variables_esc, y=serie_antes, name="Antes del escalamiento",
                            marker_color=GRIS_UNITEC,
                            text=[f"{v:.1f}%" for v in serie_antes], textposition="outside",
                        ),
                        go.Bar(
                            x=variables_esc, y=serie_desp, name="Después del escalamiento",
                            marker_color=AZUL,
                            text=[f"{v:.1f}%" for v in serie_desp], textposition="outside",
                        ),
                    ]
                )
                fig_var.update_layout(
                    title="Aporte a la varianza total antes y después del escalamiento",
                    xaxis_title="Variable",
                    yaxis_title="Aporte a la varianza total (%)",
                    barmode="group",
                    height=480,
                )
                layout_plotly(fig_var)
                st.plotly_chart(fig_var, width="stretch", theme=None, config=CONFIG_PLOTLY)
                graficado_varianza = True
        if not graficado_varianza:
            mostrar_figura(r"aporte.*varianza", "Aporte a la varianza antes y después")

        with st.expander("Histogramas antes/después y trampa de la variable ficticia"):
            for var_hist in ["avgordersize", "dias_a_1a_compra", "orderfrequency", "antiguedad_dias"]:
                ruta_hist = buscar_figura(rf"hist.*{var_hist}")
                if ruta_hist:
                    st.image(cargar_imagen_bytes(ruta_hist), caption=f"Antes y después: {var_hist}", width="stretch")
            df_trampa = csv_opcional("07_trampa_ficticia.csv")
            if df_trampa is not None:
                st.markdown("**Trampa de la variable ficticia (`07_trampa_ficticia.csv`)**")
                st.dataframe(df_trampa, width="stretch", hide_index=True)

        st.subheader("Protocolo de inconsistencias cronológicas (firstorder anterior a created)")
        df_proto = csv_opcional("16_protocolo_cronologico.csv")
        df_sens = csv_opcional("16_sensibilidad_cronologica.csv")
        if df_proto is None:
            st.info("Ejecute scripts/16_protocolo_cronologico.py para ver el protocolo.")
        else:
            st.markdown(
                "- **R1.** `ind_migrado = 1` cuando la primera compra es anterior al registro (cliente migrado).\n"
                "- **R2.** Inicio real de la relación = mín(created, firstorder) → antigüedad neta.\n"
                "- **R3.** `dias_a_1a_compra` se recorta a 0.\n"
                "- **R4.** Sensibilidad: se mantiene el campeón congelado si ninguna variante mejora el AUC en más de 1 DE."
            )
            col_p1, col_p2 = st.columns([2, 3])
            with col_p1:
                st.dataframe(df_proto, width="stretch", hide_index=True)
            with col_p2:
                mostrar_figura(r"16_desfase", "Desfase y tasa de fuga de los registros inconsistentes")
            if df_sens is not None:
                st.markdown("**Prueba de sensibilidad (`16_sensibilidad_cronologica.csv`)**")
                st.dataframe(df_sens.round(4), width="stretch", hide_index=True)

    # ---------------------------------------------------------------------
    # Pestaña 2: Torneo (validación cruzada)
    # ---------------------------------------------------------------------
    with tab_torneo:
        if df_torneo is None:
            st.info("No se encontró reportes/08_torneo_cv.csv.")
        else:
            st.subheader("Validación cruzada estratificada de 5 pliegues (entrenamiento)")
            st.dataframe(df_torneo, width="stretch", hide_index=True)

            excl_ent = ("train", "entren")
            col_rec_cv = buscar_columna(df_torneo, ["recall"], excl_ent + MARCAS_DE)
            col_auc_de = next(
                (buscar_columna(df_torneo, ["auc", m], excl_ent + ("_pr_", "_ap_")) for m in MARCAS_DE
                 if buscar_columna(df_torneo, ["auc", m], excl_ent + ("_pr_", "_ap_"))), None)
            col_rec_de = next(
                (buscar_columna(df_torneo, ["recall", m], excl_ent) for m in MARCAS_DE
                 if buscar_columna(df_torneo, ["recall", m], excl_ent)), None)

            if col_auc_cv and col_rec_cv:
                modelos_cv = df_torneo[df_torneo.columns[0]].astype(str).tolist()
                auc_cv = [valor_y_de(v) for v in df_torneo[col_auc_cv]]
                rec_cv = [valor_y_de(v) for v in df_torneo[col_rec_cv]]
                auc_de = df_torneo[col_auc_de].astype(float).tolist() if col_auc_de else [d for _, d in auc_cv]
                rec_de = df_torneo[col_rec_de].astype(float).tolist() if col_rec_de else [d for _, d in rec_cv]
                fig_torneo = go.Figure(
                    data=[
                        go.Bar(
                            x=modelos_cv, y=[m for m, _ in auc_cv], name="AUC-ROC (validación cruzada)",
                            marker_color=AZUL,
                            error_y=dict(type="data", array=auc_de, visible=None not in auc_de),
                            text=[f"{m:.3f}" for m, _ in auc_cv], textposition="outside",
                        ),
                        go.Bar(
                            x=modelos_cv, y=[m for m, _ in rec_cv], name="Recall (validación cruzada)",
                            marker_color=CELESTE_UNITEC,
                            error_y=dict(type="data", array=rec_de, visible=None not in rec_de),
                            text=[f"{m:.3f}" for m, _ in rec_cv], textposition="outside",
                        ),
                    ]
                )
                fig_torneo.update_layout(
                    title="Recall y AUC-ROC por modelo (media ± DE de 5 pliegues)",
                    xaxis_title="Modelo",
                    yaxis_title="Valor de la métrica",
                    yaxis_range=[0, 1.05],
                    barmode="group",
                    height=480,
                )
                layout_plotly(fig_torneo)
                st.plotly_chart(fig_torneo, width="stretch", theme=None, config=CONFIG_PLOTLY)
            else:
                st.info("No se identificaron las columnas de AUC-ROC y Recall en 08_torneo_cv.csv.")

        with st.expander("Controles de rigor: balanceo, etiquetas permutadas y fuga"):
            for nombre_ctrl, titulo_ctrl in [
                ("09_balanceo.csv", "Balanceo de la clase minoritaria"),
                ("09_etiquetas_permutadas.csv", "Etiquetas permutadas"),
                ("09_contraste_fuga.csv", "Contraste con variables de fuga"),
            ]:
                df_ctrl = csv_opcional(nombre_ctrl)
                if df_ctrl is not None:
                    st.markdown(f"**{titulo_ctrl} (`{nombre_ctrl}`)**")
                    st.dataframe(df_ctrl, width="stretch", hide_index=True)

    # ---------------------------------------------------------------------
    # Pestaña 3: Tribunal Final (conjunto de prueba)
    # ---------------------------------------------------------------------
    with tab_tribunal:
        if df_tribunal is None:
            st.info("No se encontró reportes/10_tribunal_metricas.csv.")
        else:
            st.subheader("Métricas en el conjunto de prueba (umbral 0.50)")
            st.dataframe(df_tribunal, width="stretch", hide_index=True)

            fila_trib_gan = fila_ganador(df_tribunal)
            cols_cm = {k: buscar_columna(df_tribunal, [f"_{k}_"]) for k in ("tn", "fp", "fn", "tp")}
            if all(cols_cm.values()):
                tn, fp, fn, tp = (int(fila_trib_gan[cols_cm[k]]) for k in ("tn", "fp", "fn", "tp"))
                fig_cm = go.Figure(
                    go.Heatmap(
                        z=[[tn, fp], [fn, tp]],
                        x=["Predice: se queda", "Predice: se fuga"],
                        y=["Real: se queda", "Real: se fuga"],
                        text=[
                            [f"<b>TN {tn:,}</b><br>Se queda y no se alertó", f"<b>FP {fp:,}</b><br>Oferta innecesaria"],
                            [f"<b>FN {fn:,}</b><br>Fuga no detectada", f"<b>TP {tp:,}</b><br>Fuga detectada"],
                        ],
                        texttemplate="%{text}",
                        textfont=dict(size=16),
                        colorscale=[[0, "#E8EEF7"], [1, AZUL]],
                        showscale=False,
                        xgap=3,
                        ygap=3,
                    )
                )
                fig_cm.update_yaxes(autorange="reversed")
                fig_cm.update_layout(
                    title=f"Matriz de confusión del ganador: {fila_trib_gan[df_tribunal.columns[0]]}",
                    xaxis_title="Predicción",
                    yaxis_title="Realidad",
                    height=460,
                )
                layout_plotly(fig_cm)
                st.plotly_chart(fig_cm, width="stretch", theme=None, config=CONFIG_PLOTLY)
            else:
                mostrar_figura(r"matriz.*confusion", "Matriz de confusión del ganador")

        col_roc, col_pr = st.columns(2)
        with col_roc:
            mostrar_figura(r"(^|_)roc($|_)", "Curvas ROC de los cuatro modelos")
        with col_pr:
            mostrar_figura(r"(^|_)pr($|_)|precision.*recall", "Curvas Precision-Recall de los cuatro modelos")

    # ---------------------------------------------------------------------
    # Pestaña 4: Calibración, umbral operativo y costos
    # ---------------------------------------------------------------------
    with tab_cal:
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            mostrar_figura(r"calibracion", "Curva de calibración antes y después")
        with col_c2:
            mostrar_figura(r"costo.*umbral", "Costo total fuera de muestra por umbral")

        st.subheader("Supuestos económicos y umbral operativo")
        fila_nada = fila_con_texto(df_costos, "nada") if df_costos is not None else None
        col_s1, col_s2, col_s3, col_s4 = st.columns(4)
        if fila_nada is not None:
            col_s1.metric("Ticket promedio (entrenamiento)", f"{float(fila_nada['ticket_promedio_train']):,.2f}")
            col_s2.metric("Costo de un Falso Negativo", f"{float(fila_nada['costo_unitario_fn']):,.2f}")
            col_s3.metric("Costo de un Falso Positivo", f"{float(fila_nada['costo_unitario_fp']):,.2f}")
        if fila_op is not None:
            col_s4.metric(
                "Umbral operativo (congelado)",
                f"{float(fila_op['umbral']):.4f}",
                f"{int(fila_op['alertas_test']):,} alertas · {float(fila_op['pct_base_alertada']):.1f} % de la base",
                delta_color="off",
            )
        if fila_nada is not None:
            st.caption(
                f"Razón de costos FN : FP = {float(fila_nada['razon_fn_fp']):.1f} : 1. "
                "Supuestos: una fuga cuesta 6 compras futuras; una oferta innecesaria, 20 % de descuento en 2 compras."
            )
            st.info(
                "Escenario conservador (6 compras por fuga), base de la decisión operativa. "
                "La pestaña «Caso financiero» lo compara con el escenario central (frecuencia anualizada, 35 : 1); "
                "el umbral operativo es el mismo en ambos porque responde a la capacidad de contacto del 20 %."
            )

        if df_calibracion is not None:
            st.subheader("Calibración en el conjunto de prueba (11_calibracion.csv)")
            st.dataframe(df_calibracion, width="stretch", hide_index=True)
            if fila_cal_050 is not None and fila_op is not None:
                st.caption(
                    f"Brier: {float(fila_cal_050['brier']):.4f} sin calibrar → {float(fila_op['brier']):.4f} calibrado. "
                    f"Probabilidad media: {float(fila_cal_050['probabilidad_media']):.3f} → "
                    f"{float(fila_op['probabilidad_media']):.3f} (tasa real {float(fila_op['tasa_base_prueba']):.3f})."
                )

        if df_costos is not None:
            st.subheader("Costo del error por escenario (11_costos.csv)")
            st.dataframe(df_costos, width="stretch", hide_index=True)
            escenarios = df_costos[df_costos.columns[0]].astype(str).tolist()
            costo_total = df_costos["costo_total"].astype(float).tolist()
            colores_esc = [
                GRIS_UNITEC if "nada" in e.lower() else (AZUL if "operativo" in e.lower() else CELESTE_UNITEC)
                for e in escenarios
            ]
            fig_costos = go.Figure(
                go.Bar(
                    x=costo_total,
                    y=escenarios,
                    orientation="h",
                    marker_color=colores_esc,
                    text=[f"{v:,.0f}" for v in costo_total],
                    textposition="outside",
                    name="Costo total",
                )
            )
            fig_costos.update_layout(
                title="Costo total del error por escenario (conjunto de prueba)",
                xaxis_title="Costo total del error",
                yaxis=dict(autorange="reversed"),
                showlegend=False,
                height=440,
            )
            layout_plotly(fig_costos)
            st.plotly_chart(fig_costos, width="stretch", theme=None, config=CONFIG_PLOTLY)

    # ---------------------------------------------------------------------
    # Pestaña 5: Importancia de variables
    # ---------------------------------------------------------------------
    with tab_imp:
        graficado_imp = False
        if df_importancia is not None:
            col_var_imp = df_importancia.columns[0]
            numericas_imp = [c for c in df_importancia.columns if pd.api.types.is_numeric_dtype(df_importancia[c])]
            col_val_imp = next((c for c in numericas_imp if not any(m in normalizar_nombre(c) for m in MARCAS_DE)), None)
            col_de_imp = next((c for c in numericas_imp if any(m in normalizar_nombre(c) for m in MARCAS_DE)), None)
            if col_val_imp:
                df_imp_orden = df_importancia.sort_values(col_val_imp, ascending=True)
                fig_imp = go.Figure(
                    go.Bar(
                        x=df_imp_orden[col_val_imp],
                        y=df_imp_orden[col_var_imp].astype(str),
                        orientation="h",
                        marker_color=AZUL,
                        error_x=dict(type="data", array=df_imp_orden[col_de_imp].tolist()) if col_de_imp else None,
                        text=df_imp_orden[col_val_imp].map(lambda v: f"{v:.4f}"),
                        textposition="outside",
                        name="Importancia",
                    )
                )
                fig_imp.update_layout(
                    title="Importancia por permutación del ganador (caída del AUC-ROC en prueba)",
                    xaxis_title="Caída del AUC-ROC al permutar la variable",
                    showlegend=False,
                    height=140 + 45 * len(df_imp_orden),
                )
                layout_plotly(fig_imp)
                st.plotly_chart(fig_imp, width="stretch", theme=None, config=CONFIG_PLOTLY)
                graficado_imp = True
            st.subheader("Tabla de importancia (10_importancia.csv)")
            st.dataframe(df_importancia, width="stretch", hide_index=True)
        if not graficado_imp:
            mostrar_figura(r"importancia", "Importancia por permutación del ganador")
        st.caption(
            "Lectura: cuánto empeora el AUC-ROC del modelo cuando se desordena cada variable. "
            "Mide dependencia del modelo, no causalidad."
        )

    # ---------------------------------------------------------------------
    # Pestaña 6: Caso financiero (ingreso en riesgo y matriz valorada)
    # ---------------------------------------------------------------------
    with tab_fin:
        df_ingreso = csv_opcional("15_ingreso_en_riesgo.csv")
        df_valorada = csv_opcional("15_matriz_valorada.csv")
        df_retorno = csv_opcional("15_retorno_campana.csv")
        if df_ingreso is None:
            st.info("Ejecute scripts/15_valoracion_financiera.py para ver el caso financiero.")
        else:
            ing = df_ingreso.set_index("concepto")["valor"]
            moneda = str(df_ingreso["unidad"].iloc[3])

            def valor_ing(texto):
                coinc = [k for k in ing.index if texto.lower() in k.lower()]
                return float(ing[coinc[0]]) if coinc else float("nan")

            col_f1, col_f2, col_f3, col_f4 = st.columns(4)
            col_f1.metric("Ingreso anual en riesgo", f"{moneda} {valor_ing('INGRESO ANUAL'):,.0f}")
            col_f2.metric("Valor de 1 punto de retención", f"{moneda} {valor_ing('punto de retención (central)'):,.0f}")
            col_f3.metric("Costo de un Falso Negativo", f"{moneda} {valor_ing('Falso Negativo (central)'):,.2f}")
            col_f4.metric("Costo de un Falso Positivo", f"{moneda} {valor_ing('Falso Positivo'):,.2f}")
            st.caption(
                "Ingreso en riesgo = clientes × tasa base de fuga × ticket promedio × frecuencia anualizada. "
                "El escenario conservador valora cada fuga en 6 compras; el central, en la frecuencia anualizada."
            )
            st.info(
                "El escenario conservador coincide con la pestaña «Fase V · Calibración y costos» (15 : 1). "
                "El central valora cada fuga con la frecuencia anualizada observada (35 : 1), según retroalimentación Avance 1."
            )
            st.dataframe(df_ingreso, width="stretch", hide_index=True)

        if df_valorada is not None:
            st.subheader("Matriz de confusión valorada (conjunto de prueba)")
            escenarios_dec = list(dict.fromkeys(df_valorada["escenario_decision"]))
            fig_val = go.Figure()
            for esc_costo, color in zip(dict.fromkeys(df_valorada["escenario_costo"]), [GRIS_UNITEC, AZUL]):
                sub = df_valorada[df_valorada["escenario_costo"] == esc_costo].set_index("escenario_decision").loc[escenarios_dec]
                fig_val.add_trace(go.Bar(
                    x=escenarios_dec, y=sub["costo_total_prueba"], name=esc_costo, marker_color=color,
                    text=sub["costo_total_prueba"].map(lambda v: f"{v:,.0f}"), textposition="outside"))
            fig_val.update_layout(
                title="Costo total del error por decisión y escenario de costo",
                xaxis_title="Decisión", yaxis_title="Costo total del error", barmode="group", height=500)
            layout_plotly(fig_val)
            st.plotly_chart(fig_val, width="stretch", theme=None, config=CONFIG_PLOTLY)
            st.dataframe(df_valorada.round(2), width="stretch", hide_index=True)

        if df_retorno is not None:
            st.subheader("Retorno de la campaña con el umbral operativo")
            st.dataframe(df_retorno.round(2), width="stretch", hide_index=True)
            st.caption("La eficacia de la oferta es un supuesto editable en scripts/15_valoracion_financiera.py.")

    # ---------------------------------------------------------------------
    # Pestaña 7 (Avance 3): Motores del abandono
    # ---------------------------------------------------------------------
    with tab_motores:
        st.subheader("Motores del abandono (Avance 3 · Explicabilidad)")
        df_imp3 = csv_opcional("18_importancia.csv")
        df_tramo = csv_opcional("18_fuga_por_tramo.csv")
        df_hip = csv_opcional("18_hipotesis.csv")

        if df_imp3 is not None and len(df_imp3) > 0:
            df_imp_ord = df_imp3.sort_values("caida_auc_media", ascending=True).reset_index(drop=True)
            n_vars = len(df_imp_ord)
            colores_imp = [CIAN if i >= n_vars - 3 else AZUL for i in range(n_vars)]
            fig_imp3 = go.Figure(
                go.Bar(
                    x=df_imp_ord["caida_auc_media"],
                    y=df_imp_ord["variable"],
                    orientation="h",
                    error_x=dict(type="data", array=df_imp_ord["caida_auc_std"], color=AZUL, thickness=2),
                    marker=dict(color=colores_imp, line=dict(color=AZUL, width=1.5)),
                    text=df_imp_ord["caida_auc_media"].map(lambda v: f"{v:.4f}"),
                    textposition="outside",
                )
            )
            fig_imp3.update_layout(
                title="Importancia por permutación (top 3 en cyan)",
                xaxis_title="Caída media en AUC-ROC",
                yaxis_title="Variable",
                height=500,
            )
            layout_plotly(fig_imp3)
            st.plotly_chart(fig_imp3, width="stretch", theme=None, config=CONFIG_PLOTLY)
        else:
            st.info("No se encontró reportes/18_importancia.csv.")

        st.subheader("Tasa de fuga observada por tramo de variable")
        if df_tramo is not None and len(df_tramo) > 0:
            vars_tramo = list(dict.fromkeys(df_tramo["variable"].astype(str)))
            var_sel = st.selectbox("Variable para inspeccionar tramos", vars_tramo, key="tramo_var_sel")
            sub_tramo = df_tramo[df_tramo["variable"].astype(str) == var_sel].copy()
            fig_tramo = go.Figure(
                go.Bar(
                    x=sub_tramo["tramo"].astype(str),
                    y=sub_tramo["tasa_fuga_pct"],
                    marker=dict(color=AZUL, line=dict(color=AZUL, width=1.5)),
                    text=sub_tramo["tasa_fuga_pct"].map(lambda v: f"{v:.2f}%"),
                    textposition="outside",
                )
            )
            fig_tramo.add_hline(
                y=20.55,
                line_dash="dash",
                line_color=CIAN,
                line_width=2.5,
                annotation_text="Tasa base (20.55%)",
                annotation_font_color=AZUL,
            )
            fig_tramo.update_layout(
                title=f"Tasa de fuga por tramo: {var_sel}",
                xaxis_title="Tramo",
                yaxis_title="Tasa de fuga (%)",
                height=440,
            )
            layout_plotly(fig_tramo)
            st.plotly_chart(fig_tramo, width="stretch", theme=None, config=CONFIG_PLOTLY)
            tabla_html(df_tramo, precision=2)
        else:
            st.info("No se encontró reportes/18_fuga_por_tramo.csv.")

        st.subheader("Veredicto de hipótesis del Avance 1")
        if df_hip is not None:
            tabla_html(df_hip)
        else:
            st.info("No se encontró reportes/18_hipotesis.csv.")

    # ---------------------------------------------------------------------
    # Pestaña 8 (Avance 3): Monetización y ROI
    # ---------------------------------------------------------------------
    with tab_roi:
        st.subheader("Monetización del riesgo y ROI de campaña (Avance 3)")
        df_mon = csv_opcional("19_monetizacion_resumen.csv")
        df_roi = csv_opcional("20_roi_estrategias.csv")
        df_sens = csv_opcional("20_sensibilidad.csv")
        df_umb = csv_opcional("27_evaluacion_umbrales_prueba.csv")

        if df_mon is not None and len(df_mon) > 0:
            mapa_mon = df_mon.set_index("concepto")["valor"].to_dict()
            c_m1, c_m2, c_m3, c_m4 = st.columns(4)
            c_m1.metric("Ingreso mensual total", f"{float(mapa_mon.get('Ingreso mensual total de cartera', 0)):,.2f} u.m.")
            c_m2.metric("Flujo mensual expuesto (RAR)", f"{float(mapa_mon.get('Flujo mensual expuesto (RAR mensual total)', 0)):,.2f} u.m.")
            c_m3.metric("LTV proyectado (3 años)", f"{float(mapa_mon.get('LTV proyectado total (horizonte 3 años)', 0)):,.2f} u.m.")
            c_m4.metric("Tasa de retención", f"{float(mapa_mon.get('Tasa de retención observada', 0)):.2f}%")

        # Tarjeta comparativa de umbrales (0.50, 0.320348 y UMBRAL_ECONOMICO)
        if df_umb is not None and len(df_umb) > 0:
            st.markdown("#### Comparativa de umbrales en prueba (27_evaluacion_umbrales_prueba.csv)")
            umbrales_obj = [
                ("Umbral estándar 0.50", 0.50),
                ("Umbral congelado (Riesgo Crítico)", 0.320348),
                (f"Umbral económico operable ({UMBRAL_ECONOMICO:.2f})", float(UMBRAL_ECONOMICO)),
            ]
            cols_u = st.columns(3)
            df_umb_num = df_umb.dropna(subset=["umbral"]).copy()
            df_umb_num["umbral_f"] = pd.to_numeric(df_umb_num["umbral"], errors="coerce")
            for idx_u, (titulo_u, val_u) in enumerate(umbrales_obj):
                sub_u = df_umb_num[(df_umb_num["umbral_f"] - val_u).abs() < 1e-4]
                with cols_u[idx_u]:
                    if len(sub_u) > 0:
                        ru = sub_u.iloc[0]
                        st.metric(
                            titulo_u,
                            f"Recall {float(ru['recall']):.4f}",
                            f"Alertado {float(ru['pct_alertado']):.2f}% | Costo cons. {float(ru['costo_total_conservador']):,.0f}",
                            delta_color="off",
                        )
                    else:
                        st.metric(titulo_u, "Sin datos")
            tabla_html(df_umb, precision=4)

        if df_roi is not None and len(df_roi) > 0:
            st.markdown("#### ROI por estrategia y método de oferta")
            fig_roi = go.Figure()
            fig_roi.add_trace(
                go.Bar(
                    x=df_roi["estrategia"],
                    y=df_roi["roi_fijo_pct"],
                    name="Oferta fija",
                    marker=dict(color=AZUL, line=dict(color=AZUL, width=1.5)),
                    text=df_roi["roi_fijo_pct"].map(lambda v: f"{v:.1f}%"),
                    textposition="outside",
                )
            )
            fig_roi.add_trace(
                go.Bar(
                    x=df_roi["estrategia"],
                    y=df_roi["roi_proporcional_pct"],
                    name="Oferta proporcional",
                    marker=dict(color=CIAN, line=dict(color=AZUL, width=1.5)),
                    text=df_roi["roi_proporcional_pct"].map(lambda v: f"{v:.1f}%"),
                    textposition="outside",
                )
            )
            fig_roi.update_layout(
                title="ROI (%) por estrategia y método de costeo",
                xaxis_title="Estrategia",
                yaxis_title="ROI (%)",
                barmode="group",
                height=480,
            )
            layout_plotly(fig_roi)
            st.plotly_chart(fig_roi, width="stretch", theme=None, config=CONFIG_PLOTLY)

        if df_sens is not None and len(df_sens) > 0:
            st.markdown("#### Análisis de sensibilidad (Tornado)")
            est_tor = st.selectbox(
                "Estrategia para diagrama tornado",
                list(dict.fromkeys(df_sens["estrategia"].astype(str))),
                index=list(dict.fromkeys(df_sens["estrategia"].astype(str))).index("valor_esperado")
                if "valor_esperado" in df_sens["estrategia"].values
                else 0,
                key="tornado_est",
            )
            sub_tor = df_sens[df_sens["estrategia"] == est_tor].sort_values("amplitud_pp", ascending=True)
            roi_base_t = float(sub_tor["roi_base_pct"].iloc[0])
            fig_tor = go.Figure()
            fig_tor.add_trace(
                go.Bar(
                    y=sub_tor["etiqueta_parametro"],
                    x=sub_tor["roi_bajo_pct"] - roi_base_t,
                    base=roi_base_t,
                    orientation="h",
                    name="Escenario bajo",
                    marker=dict(color=AZUL, line=dict(color=AZUL, width=1.2)),
                )
            )
            fig_tor.add_trace(
                go.Bar(
                    y=sub_tor["etiqueta_parametro"],
                    x=sub_tor["roi_alto_pct"] - roi_base_t,
                    base=roi_base_t,
                    orientation="h",
                    name="Escenario alto",
                    marker=dict(color=CIAN, line=dict(color=AZUL, width=1.2)),
                )
            )
            fig_tor.add_vline(x=roi_base_t, line_color=AZUL, line_width=2, line_dash="dash")
            fig_tor.update_layout(
                title=f"Diagrama Tornado ({est_tor} · ROI base {roi_base_t:.1f}%)",
                xaxis_title="ROI (%)",
                yaxis_title="Parámetro",
                barmode="overlay",
                height=460,
            )
            layout_plotly(fig_tor)
            st.plotly_chart(fig_tor, width="stretch", theme=None, config=CONFIG_PLOTLY)

        # Simulador interactivo de ROI leyendo datos/cartera_valorada.parquet
        st.markdown("#### Simulador interactivo de ROI sobre la cartera valorada")
        df_cartera_sim = cargar_cartera_valorada()
        if df_cartera_sim is None:
            st.info("No se encontró datos/cartera_valorada.parquet para el simulador.")
        else:
            cs1, cs2, cs3, cs4 = st.columns(4)
            s_eficacia = cs1.slider("Eficacia de retención", 0.15, 0.45, float(EFICACIA_RETENCION), 0.01, key="sim_ef")
            s_margen = cs2.slider("Margen bruto", 0.25, 0.45, float(MARGEN), 0.01, key="sim_mg")
            s_oferta = cs3.slider("Costo de oferta fija (u.m.)", 12.44, 37.31, float(OFERTA_FIJA), 0.50, key="sim_of")
            s_capacidad = cs4.slider("Capacidad de contacto", 0.10, 0.30, float(CAPACIDAD), 0.01, key="sim_cap")

            prob_v = df_cartera_sim["prob"].to_numpy()
            ing_anual_v = df_cartera_sim["ingreso_anual"].to_numpy()
            ticket_v = df_cartera_sim["avgordersize"].to_numpy()
            ret_v = 1.0 - prob_v
            factor_vpn = sum((ret_v ** t) / ((1.0 + float(TASA_DESCUENTO)) ** t) for t in range(1, int(HORIZONTE_ANIOS) + 1))
            ltv_v = ing_anual_v * s_margen * factor_vpn
            n_cont = int(round(s_capacidad * len(df_cartera_sim)))

            filas_sim_roi = []
            for est_nombre, crit in [("probabilidad", prob_v), ("valor_esperado", prob_v * ltv_v)]:
                idx_top = (-crit).argsort(kind="mergesort")[:n_cont]
                ben = float((prob_v[idx_top] * s_eficacia * ltv_v[idx_top]).sum())
                c_fijo = float(n_cont * (float(COSTO_CONTACTO) + s_oferta))
                c_prop = float((float(COSTO_CONTACTO) + float(DESCUENTO_PROPORCIONAL) * float(COMPRAS_OFERTA) * ticket_v[idx_top]).sum())
                filas_sim_roi.append({
                    "estrategia": est_nombre,
                    "contactos": n_cont,
                    "beneficio_bruto": round(ben, 2),
                    "costo_fijo": round(c_fijo, 2),
                    "roi_fijo_pct": round((ben - c_fijo) / c_fijo * 100.0, 2) if c_fijo > 0 else 0.0,
                    "costo_proporcional": round(c_prop, 2),
                    "roi_proporcional_pct": round((ben - c_prop) / c_prop * 100.0, 2) if c_prop > 0 else 0.0,
                })
            df_sim_res = pd.DataFrame(filas_sim_roi)
            tabla_html(df_sim_res, precision=2)

    # ---------------------------------------------------------------------
    # Pestaña 9 (Avance 3): Prescripción
    # ---------------------------------------------------------------------
    with tab_presc:
        st.subheader("Prescripción por segmento y táctica (Avance 3)")
        df_seg = csv_opcional("21_resumen_segmentos.csv")
        df_tac = csv_opcional("21_resumen_tacticas.csv")
        df_presc_cli = csv_opcional("21_prescripcion_por_cliente.csv")

        if df_seg is not None and len(df_seg) > 0:
            df_seg_ord = df_seg.sort_values("rar_mensual_total", ascending=False).reset_index(drop=True)
            colores_seg = [CIAN if i == 0 else AZUL for i in range(len(df_seg_ord))]
            fig_seg = go.Figure(
                go.Bar(
                    x=df_seg_ord["segmento"],
                    y=df_seg_ord["rar_mensual_total"],
                    marker=dict(color=colores_seg, line=dict(color=AZUL, width=1.5)),
                    text=df_seg_ord["rar_mensual_total"].map(lambda v: f"{v:,.0f}"),
                    textposition="outside",
                )
            )
            fig_seg.update_layout(
                title="Flujo mensual expuesto (RAR) por segmento",
                xaxis_title="Segmento",
                yaxis_title="RAR mensual total (u.m.)",
                height=480,
            )
            layout_plotly(fig_seg)
            st.plotly_chart(fig_seg, width="stretch", theme=None, config=CONFIG_PLOTLY)

        st.markdown("#### Resumen de tácticas prescriptivas")
        if df_tac is not None:
            tabla_html(df_tac, precision=2)
        else:
            st.info("No se encontró reportes/21_resumen_tacticas.csv.")

        if df_presc_cli is None:
            docs_alertas, err_al = leer_coleccion("alertas_retencion")
            if err_al:
                st.caption("Modo respaldo sin red")
            if docs_alertas:
                df_presc_cli = pd.DataFrame([d for _, d in docs_alertas])

        if df_presc_cli is not None and len(df_presc_cli) > 0:
            st.markdown("#### Buscador de acción directa por cliente (`custid`)")
            q_custid = st.text_input("Buscar custid", placeholder="Ej. NQQTH5 o YJ4PTQ", key="buscar_custid").strip()
            if q_custid:
                coinc = df_presc_cli[df_presc_cli["custid"].astype(str).str.upper() == q_custid.upper()]
                if len(coinc) == 0:
                    st.warning(f"No se encontró el cliente '{q_custid}' en alertas activas/prescripción local.")
                else:
                    r_cli = coinc.iloc[0]
                    ca1, ca2, ca3, ca4 = st.columns(4)
                    ca1.metric("Segmento", str(r_cli["segmento"]))
                    ca2.metric("Táctica", str(r_cli["tactica"]))
                    ca3.metric("Probabilidad de fuga", f"{float(r_cli['prob']):.4f}")
                    ca4.metric("Valor neto esperado", f"{float(r_cli['valor_neto']):,.2f} u.m.")
                    st.info(
                        f"**Acción directa:** {r_cli.get('accion', 'n/d')} · **Canal:** {r_cli.get('canal', 'n/d')} · "
                        f"**Responsable:** {r_cli.get('responsable', 'n/d')} · **Plazo:** {r_cli.get('plazo', 'n/d')}"
                    )

            st.markdown("#### Lista priorizada de los 50 primeros clientes")
            top50 = df_presc_cli.sort_values("prioridad", ascending=True).head(50)
            cols_top50 = [c for c in ["prioridad", "custid", "segmento", "tactica", "prob", "valor_neto", "accion", "canal", "responsable"] if c in top50.columns]
            tabla_html(top50[cols_top50], precision=2)
        else:
            st.info("No se encontró detalle de prescripción local ni en Firestore (alertas_retencion).")

    # ---------------------------------------------------------------------
    # Pestaña 10: Evaluador de riesgo interactivo (modelo congelado, solo predice)
    # ---------------------------------------------------------------------
    with tab_eval:
        st.subheader("Evaluador de riesgo de fuga para un perfil de cliente")
        modelo_campeon = meta_campeon = None
        if not RUTA_MODELO.exists():
            st.info("El evaluador interactivo requiere modelos/pipeline_campeon_v1.joblib (disponible en ejecución local).")
        else:
            try:
                modelo_campeon, meta_campeon = cargar_campeon()
            except Exception as err_mod:
                st.info(f"Evaluador interactivo no disponible en este entorno ({type(err_mod).__name__}).")
        if modelo_campeon is not None:
            umbral_eval = float(meta_campeon.get("umbral_operativo",
                                                 fila_op["umbral"] if fila_op is not None else 0.5))
            df_ing_eval = csv_opcional("15_ingreso_en_riesgo.csv")
            costo_fp_eval = float(fila_nada_global["costo_unitario_fp"]) if fila_nada_global is not None else 0.0

            col_e1, col_e2 = st.columns([1, 1])
            with col_e1:
                ticket_sim = st.slider("Ticket promedio por compra (avgordersize)", 0.0, 400.0, 62.0, 1.0)
                frecuencia_sim = st.slider("Frecuencia de compra (pedidos por día)", 0.0, 1.0, 0.04, 0.01)
                antiguedad_sim = st.slider("Antigüedad (días desde el registro)", 0, 3500, 1600, 10)
                dias_compra_sim = st.slider("Días entre el registro y la primera compra", 0, 1500, 0, 1)
            with col_e2:
                cats_conocidas = meta_campeon.get("categorias_conocidas", {})
                opciones_ciudad = list(cats_conocidas.get("city", ["CBA", "CHT", "SAP", "TGU"])) + ["Otra"]
                opciones_dia = list(
                    cats_conocidas.get(
                        "favoriteday",
                        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
                    )
                ) + ["Otra"]
                ciudad_sim = st.selectbox(
                    "Ciudad",
                    opciones_ciudad,
                    index=opciones_ciudad.index("TGU") if "TGU" in opciones_ciudad else 0,
                )
                dia_sim = st.selectbox(
                    "Día preferido de compra",
                    opciones_dia,
                    index=opciones_dia.index("Friday") if "Friday" in opciones_dia else 0,
                )
                paperless_sim = st.toggle("Comunicación sin papel", value=True)
                refill_sim = st.toggle("Reabastecimiento automático", value=False)
                domicilio_sim = st.toggle("Entrega a domicilio", value=False)

            perfil = pd.DataFrame([{
                "avgordersize": ticket_sim, "dias_a_1a_compra": dias_compra_sim,
                "orderfrequency": frecuencia_sim, "antiguedad_dias": antiguedad_sim,
                "city": ciudad_sim, "favoriteday": dia_sim,
                "paperlesscommunication": int(paperless_sim), "automaticrefill": int(refill_sim),
                "doorstepdelivery": int(domicilio_sim),
            }])
            columnas_modelo = meta_campeon.get("variables_entrada", list(perfil.columns))
            prob_sim = float(modelo_campeon.predict_proba(perfil[columnas_modelo])[:, 1][0])
            alerta = prob_sim >= umbral_eval
            compras_anuales = max(1.0, frecuencia_sim * 365)
            ingreso_cliente = ticket_sim * compras_anuales
            riesgo_esperado = prob_sim * ingreso_cliente

            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob_sim * 100,
                number=dict(suffix=" %", font=dict(size=40, color=AZUL)),
                gauge=dict(
                    axis=dict(range=[0, 100], tickfont=dict(size=16, color=AZUL)),
                    bar=dict(color="#B3261E" if alerta else AZUL),
                    bgcolor="white",
                    steps=[dict(range=[0, umbral_eval * 100], color="#E8EEF7"),
                           dict(range=[umbral_eval * 100, 100], color="#F6DCDA")],
                    threshold=dict(line=dict(color="#4A4A4A", width=4), value=umbral_eval * 100),
                ),
            ))
            fig_gauge.update_layout(title="Probabilidad calibrada de fuga", height=380)
            layout_plotly(fig_gauge)
            st.plotly_chart(fig_gauge, width="stretch", theme=None, config=CONFIG_PLOTLY)

            col_r1, col_r2, col_r3 = st.columns(3)
            col_r1.metric("Decisión con el umbral operativo",
                          "ALERTA: contactar" if alerta else "Sin alerta",
                          f"umbral {umbral_eval:.4f}", delta_color="off")
            col_r2.metric("Ingreso anual del cliente", f"{ingreso_cliente:,.2f}",
                          f"{compras_anuales:.1f} compras al año", delta_color="off")
            col_r3.metric("Ingreso esperado en riesgo", f"{riesgo_esperado:,.2f}",
                          f"oferta: {costo_fp_eval:,.2f}" if costo_fp_eval else None, delta_color="off")
            st.caption(
                "El evaluador usa el pipeline congelado (pipeline_campeon_v1.joblib) solo para predecir: no reentrena "
                "ni cambia el umbral. Ingreso anual = ticket × máx(1, frecuencia × 365)."
            )

            if st.button("Registrar esta simulación en Firestore"):
                ok, error = registrar_simulacion({
                    "fecha": pd.Timestamp.now().isoformat(timespec="seconds"),
                    "perfil": {k: (v.item() if hasattr(v, "item") else v) for k, v in perfil.iloc[0].items()},
                    "probabilidad": prob_sim, "umbral": umbral_eval, "alerta": bool(alerta),
                    "ingreso_anual": ingreso_cliente, "ingreso_en_riesgo": riesgo_esperado,
                    "modelo": "pipeline_campeon_v1", "tipo": "perfil hipotético (no es un cliente real)",
                })
                if ok:
                    st.success("Simulación registrada en la colección auditoria_simulaciones.")
                else:
                    st.warning(f"No se pudo registrar en Firestore ({error}).")

    # ---------------------------------------------------------------------
    # Pestaña 8: Auditoría en Cloud Firestore (lectura reactiva)
    # ---------------------------------------------------------------------
    with tab_nube:
        st.subheader("Métricas persistidas en Cloud Firestore")
        if st.button("Actualizar desde Firestore"):
            leer_coleccion.clear()
        docs_modelos, error_fs = leer_coleccion("auditoria_modelos")
        if error_fs:
            st.caption("Modo respaldo sin red")
        if docs_modelos is None:
            st.warning("Firestore no disponible. Se muestran los CSV locales como respaldo.")
            if df_tribunal is not None:
                tabla_html(df_tribunal)
        else:
            st.success(f"Fuente: colección auditoria_modelos · {len(docs_modelos)} documentos · caché de 600 s.")
            filas_fs = []
            for id_doc, datos in docs_modelos:
                if id_doc in ("campeon", "valoracion_financiera") or id_doc.startswith("avance3_"):
                    continue
                prueba = datos.get("prueba") or {}
                vc = datos.get("validacion_cruzada") or {}
                filas_fs.append({
                    "modelo": id_doc,
                    "auc_cv": next((v for k, v in vc.items() if "auc" in k and "entren" not in k
                                    and "pr" not in k and "de" not in k.split("_")), None),
                    "recall_prueba": prueba.get("recall"),
                    "auc_prueba": next((v for k, v in prueba.items() if "auc" in k and not k.startswith("pr")), None),
                    "tn": prueba.get("tn"), "fp": prueba.get("fp"), "fn": prueba.get("fn"), "tp": prueba.get("tp"),
                    "fecha_registro": datos.get("fecha_registro"),
                })
            if filas_fs:
                tabla_html(pd.DataFrame(filas_fs))
            campeon_fs = dict(docs_modelos).get("campeon")
            if campeon_fs:
                st.markdown("**Documento `auditoria_modelos/campeon`**")
                col_n1, col_n2, col_n3 = st.columns(3)
                col_n1.metric("Umbral operativo", f"{float(campeon_fs.get('umbral_operativo') or float('nan')):.4f}")
                col_n2.metric("Brier calibrado", f"{float(campeon_fs.get('brier_calibrado_prueba') or float('nan')):.4f}")
                col_n3.metric("Hiperparámetros", str(campeon_fs.get("hiperparametros", "")))
                st.caption(f"Huella SHA-256 del pipeline: {campeon_fs.get('huella_pipeline_sha256', 'n/d')}")
            docs_sim, _ = leer_coleccion("auditoria_simulaciones")
            if docs_sim:
                st.markdown(f"**Simulaciones registradas desde el evaluador: {len(docs_sim)}**")
                tabla_html(pd.DataFrame([{
                    "fecha": s.get("fecha"), "probabilidad": s.get("probabilidad"), "alerta": s.get("alerta"),
                    "ingreso_en_riesgo": s.get("ingreso_en_riesgo")} for _, s in docs_sim]).sort_values("fecha"))

# =========================================================================
# Vista 3: Predicción ciega (defensa)
# =========================================================================
elif vista_activa == "Vista 3 · Predicción ciega (defensa)":
    st.title("Vista 3 · Predicción ciega (defensa)")

    if st.button("Actualizar desde la base"):
        leer_coleccion.clear()
        st.rerun()

    docs_ciegos, err_ciego = leer_coleccion("predicciones_ciegas")
    if err_ciego:
        st.caption("Modo respaldo sin red")

    if not docs_ciegos:
        st.info("Esperando el archivo ciego")
    else:
        mapa_ciegos = dict(docs_ciegos)
        resumen = mapa_ciegos.get("resumen") or next(
            (d for _, d in docs_ciegos if isinstance(d, dict) and ("hash_archivo" in d or "clientes_procesados" in d)),
            docs_ciegos[0][1],
        )

        # 1. Tarjetas superiores
        cv1, cv2, cv3, cv4 = st.columns(4)
        cv1.metric("Hash del archivo", str(resumen.get("hash_archivo", "n/d"))[:16])
        cv2.metric("Clientes procesados", f"{int(resumen.get('clientes_procesados', 0)):,}")
        cv3.metric("Alertas emitidas", f"{int(resumen.get('alertas', 0)):,}")
        cv4.metric("Fecha de ejecución", str(resumen.get("fecha", "n/d")))

        # 2. Tabla de PSI por variable con semáforo
        psi_datos = resumen.get("psi_por_variable") or resumen.get("psi") or []
        if psi_datos:
            st.subheader("Estabilidad poblacional (PSI) por variable")
            df_psi = pd.DataFrame(psi_datos)
            col_psi = "psi" if "psi" in df_psi.columns else df_psi.columns[-1]

            def semaforo_psi(v):
                val = float(v)
                if val < 0.10:
                    return "Verde (Estable < 0.10)"
                if val <= 0.25:
                    return "Ámbar (Moderado 0.10–0.25)"
                return "Rojo (Severo > 0.25)"

            df_psi["semaforo"] = df_psi[col_psi].map(semaforo_psi)
            tabla_html(df_psi, precision=4)

        # 3. Métricas estimadas rotuladas explícitamente
        metricas_est = resumen.get("metricas_estimadas") or {}
        if metricas_est:
            st.subheader("Métricas estimadas (ESTIMACIÓN, no resultado observado)")
            st.warning("ESTIMACIÓN, no resultado observado")
            cols_me = st.columns(min(4, max(1, len(metricas_est))))
            for i_m, (k_m, v_m) in enumerate(metricas_est.items()):
                cols_me[i_m % len(cols_me)].metric(f"{k_m} (ESTIMACIÓN)", str(v_m))

        # 4. Distribución por segmento
        dist_seg = resumen.get("distribucion_segmentos") or []
        if dist_seg:
            st.subheader("Distribución por segmento (archivo ciego)")
            df_ds = pd.DataFrame(dist_seg)
            fig_ds = go.Figure(
                go.Bar(
                    x=df_ds.iloc[:, 0],
                    y=df_ds.iloc[:, 1],
                    marker=dict(color=AZUL, line=dict(color=AZUL, width=1.5)),
                    text=df_ds.iloc[:, 1].map(lambda v: f"{int(v):,}"),
                    textposition="outside",
                )
            )
            fig_ds.update_layout(
                title="Distribución de clientes ciegos por segmento",
                xaxis_title="Segmento",
                yaxis_title="Clientes",
                height=440,
            )
            layout_plotly(fig_ds)
            st.plotly_chart(fig_ds, width="stretch", theme=None, config=CONFIG_PLOTLY)

        # 5. Lista de alertas del archivo ciego
        alertas_ciegas = resumen.get("alertas_lista") or [
            d for id_d, d in docs_ciegos if id_d != "resumen" and isinstance(d, dict) and "custid" in d
        ]
        if alertas_ciegas:
            st.subheader("Alertas del archivo ciego")
            tabla_html(pd.DataFrame(alertas_ciegas), max_filas=200, precision=4)
