# Model card · pipeline_campeon_v1

**Proyecto:** Retención de clientes (Training_data.csv) · AN74202 Analítica de Marketing y el Consumidor · UNITEC
**Fecha de congelamiento:** 2026-12-10 11:04:50
**Estado:** CONGELADO. Desde esta fecha no se cambian algoritmo, variables ni umbral.

## 1. Etiqueta
`churn = 1 − retained` (1 = el cliente se fuga). Tasa de fuga en la matriz de modelado: 0.2055 (6,124 de 29,804 clientes).

## 2. Variables de entrada
| Grupo | Variables | Transformación |
|---|---|---|
| Numéricas asimétricas | avgordersize, dias_a_1a_compra | Imputación mediana + log1p + Z-Score |
| Numérica con 61 % de ceros | orderfrequency | Rango normal (QuantileTransformer) + Z-Score |
| Numérica simétrica | antiguedad_dias | Z-Score |
| Nominales | city, favoriteday | One-hot con drop="first" (regla N − 1) |
| Binarias | paperlesscommunication, automaticrefill, doorstepdelivery | Sin transformar |

**Variables excluidas:**
- `custid`: Identificador sin poder predictivo
- `numberofemails`: Fuga de información (Avance 1)
- `emailopentate`: Fuga de información (cero estructural)
- `emailclickrate`: Fuga de información (cero estructural)
- `lastorder`: Posterior a la ventana de observación
- `created / firstorder`: Reemplazadas por antiguedad_dias y dias_a_1a_compra

## 3. Preprocesamiento
Todas las transformaciones viven dentro del Pipeline y se ajustan solo con el entrenamiento. Origen: scripts/preprocesador.py (Directiva 10).
Constante del pipeline: `FECHA_REF = 2018-01-16` (antigüedad en días a esa fecha). Los días a la primera compra negativos se recortan a 0.

## 4. Algoritmo
`HistGradientBoostingClassifier(class_weight="balanced", random_state=42)` con hiperparámetros {"learning_rate": 0.1, "max_depth": 5, "max_iter": 200}, calibrado con `CalibratedClassifierCV(method="isotonic", cv=5)`.

## 5. Validación
StratifiedKFold de 5 pliegues, barajado, semilla 42, sobre 23,843 clientes de entrenamiento. Conjunto de prueba (Tribunal Final): 5,961 clientes (1,225 fugas). Fuente: reportes/08_torneo_cv.csv.

| Métrica (validación cruzada) | Valor |
|---|---|
| AUC-ROC | 0.7324 ± 0.0039 |
| Recall | 0.6791 ± 0.0098 |
| PR-AUC | 0.4005 |

## 6. Rango esperado de la métrica primaria
**AUC-ROC esperado: 0.7246 a 0.7401** (media ± 2 desviaciones de la validación cruzada).

| Métrica en prueba | Sin calibrar (umbral 0.50) | Calibrado (umbral operativo) |
|---|---|---|
| AUC-ROC | 0.7378 | 0.7398 |
| PR-AUC | 0.4060 | 0.4025 |
| Recall | 0.7012 | 0.3886 |
| Precisión | 0.3424 | 0.4273 |
| F1 | 0.4601 | 0.4070 |
| Exactitud (diagnóstico) | 0.6618 | 0.7673 |
| TN / FP / FN / TP | 3086 / 1650 / 366 / 859 | 4098 / 638 / 749 / 476 |
| Recall en el 20 % superior · lift en el 10 % superior | 0.4082 · 2.38 | |

## 7. Umbral
**Umbral operativo congelado: 0.320348** (percentil 80 de probabilidades calibradas fuera de muestra; objetivo: señalar al 20 % de la base). En prueba señala al 18.69 % de los clientes (1,114 alertas); la diferencia con el 20 % se debe a los empates que produce la calibración isotónica.

## 8. Calibración
| | Sin calibrar | Calibrado |
|---|---|---|
| Brier (prueba) | 0.2061 | 0.1440 |
| Probabilidad media | 0.4437 | 0.2034 |
| Tasa real de fuga | 0.2055 | 0.2055 |

## 9. Economía del error (supuestos editables, Directiva 14)
Costo de un Falso Negativo: 373.08 · Costo de un Falso Positivo: 24.87 · Razón: 15.0 : 1.

| Escenario en prueba | Costo total | Ahorro frente a no actuar |
|---|---|---|
| No hacer nada | 457,024.42 | — |
| Umbral 0.50 sin calibrar | 177,586.63 | 279,437.79 |
| Umbral operativo (capacidad 20 %) | 295,306.17 | 161,718.25 |

## 10. Riesgos y limitaciones
- La variable más influyente es la antigüedad (cohorte de registro): si el archivo ciego proviene de otra cohorte, vigilar deriva (PSI).
- Los costos del error dependen de supuestos (6 compras perdidas, 20 % de descuento en 2 compras) que deben validarse en el Avance 3.
- El umbral operativo responde a la capacidad (20 %), no al óptimo económico, que señalaría a la mayoría de la base.
- Las variables de correo se excluyeron por fuga de información; el modelo no debe reentrenarse con ellas.

## 11. Trazabilidad
| Elemento | Valor |
|---|---|
| SHA-256 del dato crudo (Training_data.csv) | `4692BD31AEE483D9A7ECE66D282E68A3AC02337DE32424507FC27F57A9D6BC0D` |
| SHA-256 del pipeline (pipeline_campeon_v1.joblib) | `2EF5A84640B42729FD081B3F06C24844B0DF28EF79DEF5970759610C086E4FDA` |
| Python / scikit-learn / pandas / numpy | 3.15.2 / 1.9.1 / 3.1.2 / 2.5.5 |
| Dependencias | requirements_congelado.txt |
| Reproducibilidad | APROBADA (diferencia máxima al recargar: 0.00e+00; tolerancia 0.001) |
