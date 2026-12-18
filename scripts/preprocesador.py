"""Módulo reutilizable de preprocesamiento sin fuga de información (AN74202)."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    QuantileTransformer,
    StandardScaler,
)

# Semilla global del proyecto
SEMILLA = 42

# Definición canónica de grupos de variables de la matriz de modelado
VARS_LOG = ["avgordersize", "dias_a_1a_compra"]
VARS_QUANTILE = ["orderfrequency"]
VARS_SOLO_ESCALA = ["antiguedad_dias"]
VARS_NUMERICAS = VARS_LOG + VARS_QUANTILE + VARS_SOLO_ESCALA
VARS_NOMINALES = ["city", "favoriteday"]
VARS_BINARIAS = ["paperlesscommunication", "automaticrefill", "doorstepdelivery"]
VARIABLE_OBJETIVO = "churn"


def construir_preprocesador(random_state: int = SEMILLA) -> ColumnTransformer:
    """Construye el ColumnTransformer de Fase IV listo para integrarse en un Pipeline.

    Transformaciones aplicadas por grupo:
      - avgordersize y dias_a_1a_compra: SimpleImputer(median) -> log1p -> StandardScaler
      - orderfrequency: QuantileTransformer(normal, n_quantiles=1000) -> StandardScaler
      - antiguedad_dias: StandardScaler
      - city y favoriteday: OneHotEncoder(drop='first', handle_unknown='ignore')
      - paperlesscommunication, automaticrefill, doorstepdelivery: passthrough
    """
    pipe_log = Pipeline(
        steps=[
            ("imputador", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("escalador", StandardScaler()),
        ]
    )

    pipe_quantile = Pipeline(
        steps=[
            (
                "cuantil",
                QuantileTransformer(
                    output_distribution="normal",
                    n_quantiles=1000,
                    random_state=random_state,
                ),
            ),
            ("escalador", StandardScaler()),
        ]
    )

    pipe_escala = Pipeline(
        steps=[
            ("escalador", StandardScaler()),
        ]
    )

    codificador_nominal = OneHotEncoder(
        drop="first",
        handle_unknown="ignore",
        sparse_output=False,
    )

    preprocesador = ColumnTransformer(
        transformers=[
            ("num_log", pipe_log, VARS_LOG),
            ("num_cuantil", pipe_quantile, VARS_QUANTILE),
            ("num_escala", pipe_escala, VARS_SOLO_ESCALA),
            ("nominales_ohe", codificador_nominal, VARS_NOMINALES),
            ("binarias", "passthrough", VARS_BINARIAS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocesador
