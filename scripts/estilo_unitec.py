"""Estilos gráficos institucionales UNITEC para Matplotlib y Plotly."""

import matplotlib as mpl
from cycler import cycler

# Colores institucionales UNITEC
AZUL = "#002D72"
CIAN = "#00FFFF"


def aplicar_estilo():
    """Configura los parámetros globales de Matplotlib con el estilo UNITEC."""
    mpl.rcParams.update(
        {
            # Color principal de la institución
            "axes.prop_cycle": cycler(color=[AZUL]),
            "lines.color": AZUL,
            "patch.facecolor": AZUL,
            "text.color": AZUL,
            "axes.labelcolor": AZUL,
            "xtick.color": AZUL,
            "ytick.color": AZUL,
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


def resaltar(barras, indices, etiquetas=None):
    """Pinta de cyan (#00FFFF) con borde azul (#002D72) las barras indicadas y asegura etiquetas en #002D72."""
    indices_lista = [indices] if isinstance(indices, int) else list(indices)
    for idx in indices_lista:
        barra = barras[idx]
        barra.set_facecolor(CIAN)
        barra.set_edgecolor(AZUL)
        barra.set_linewidth(1.8)

    # Garantizar que las etiquetas de datos se muestren en #002D72 y nunca en cyan
    if etiquetas is not None:
        for et in etiquetas:
            et.set_color(AZUL)

    eje = getattr(barras, "axes", None)
    if eje is not None:
        for texto in eje.texts:
            texto.set_color(AZUL)

    return barras
