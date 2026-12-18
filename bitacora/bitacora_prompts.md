# Bitácora de prompts - AN74202 Avance 1

Proyecto: Retención de clientes (Training\_data.csv)
Herramienta de IA: Google Antigravity - modelo Gemini 4 Hydrogen High
Python: 3.15 (decisión del equipo; la guía de cátedra indica 3.11)



\## Directiva 0 - Contexto y reglas del proyecto

Fecha y hora: 2026-12-04 11:05

Prompt enviado:Trabaja en el directorio actual. Es un proyecto académico de analítica de retención de clientes (AN74202, UNITEC). Reglas permanentes:

1\. El archivo ARCHIVO/Training\_data.csv es inmutable: léelo solo con pandas usando encoding="utf-8-sig" y dtype={"custid": str}; nunca lo escribas, muevas ni renombres.

2\. Las fechas created, firstorder y lastorder se leen como texto y se convierten con format="%d/%m/%y" y errors="coerce".

3\. Usa random\_state=42 en todo muestreo.

4\. Todo gráfico usa el módulo scripts/estilo\_unitec.py: color #002D72, fondo blanco, sin cuadrículas, títulos y etiquetas de ejes y ticks tamaño 18 en negrita, 300 DPI.

5\. Cada script exporta sus tablas a reportes/ (CSV, UTF-8 con BOM para Excel) y sus figuras a reportes/figuras/.

6\. Nunca imprimas en consola el contenido de credenciales/CREDENCIALES.json.

7\. Código lineal, comentado en español, ejecutable de arriba hacia abajo.

8\. El proyecto usa Python 3.15 con el entorno .venv; instala librerías únicamente desde requirements\_congelado.txt y no cambies sus versiones.

9\. Ejecuta todo script con .\\.venv\\Scripts\\python.exe (nunca con el python global).

Como única acción, ejecuta .\\.venv\\Scripts\\python.exe --version y muéstrame el resultado. Confirma que entendiste las reglas y no crees archivos todavía.



Resultado: El agente confirmó las reglas y reportó Python 3.15.2. Se autorizó 1 comando.



\## Directiva 1 - Módulo de estilo institucional

Fecha y hora: 2026-12-04 11:11

Prompt enviado: Crea scripts/estilo\_unitec.py con una función aplicar\_estilo() que configure matplotlib: color principal #002D72, fondo blanco, axes.grid=False, spines superior y derecho ocultos, font.size=18, font.weight="bold", axes.titlesize=18, axes.titleweight="bold", axes.labelsize=18, axes.labelweight="bold", xtick/ytick labelsize=18, savefig.dpi=300 y savefig.bbox="tight". Agrega una constante AZUL="#002D72" y una función layout\_plotly(fig) que aplique a figuras Plotly plantilla "plotly\_white", showgrid=False en ambos ejes, fuente tamaño 18 y títulos en negrita. No ejecutes nada.



Resultado: El agente creó correctamente el script de etilo\_unitec.py y lo guardó en las carpetas asignadas en el disco C.



\## Directiva 2 - Certificación de enlace

Fecha y hora: 2026-12-04 11:43

Prompt enviado: Crea scripts/00\_probar\_conexion.py y ejecútalo. El script debe: (1) localizar credenciales/CREDENCIALES.json sin imprimir su contenido; (2) inicializar firebase\_admin con Firestore e imprimir el ID del proyecto; (3) escribir en la colección diagnostico\_conexion el documento prueba con estado="CONEXION\_CERTIFICADA", asignatura="AN74202", dataset="Training\_data.csv" y periodo="Q4 2026"; (4) leerlo de vuelta y verificar que coincide; (5) imprimir las cuatro compuertas aprobadas y "VEREDICTO FINAL: CERTIFICADO". Ejecuta: python scripts/00\_probar\_conexion.py



Resultado: \[APROBADA] Compuerta 1: Archivo de credenciales localizado correctamente.

ID del proyecto: an74202-q4-2026-retencion

\[APROBADA] Compuerta 2: Firebase Admin y Firestore inicializados.

\[APROBADA] Compuerta 3: Documento 'prueba' escrito en 'diagnostico\_conexion'.

\[APROBADA] Compuerta 4: Lectura y verificación de coincidencia exitosas.

VEREDICTO FINAL: CERTIFICADO



\## Directiva 3 - Auditoría Forense del dato crudo

Fecha y hora: 2026-12-04 12:05

Prompt enviado: Crea scripts/01\_auditoria\_forense.py y ejecútalo. El script debe:

1\. Leer ARCHIVO/Training\_data.csv según las reglas de la Directiva 0 y reportar filas, columnas y tipos.

2\. Nulos explícitos por columna (conteo y %). Luego nulos ocultos: cadenas de fecha que no se pueden convertir (centinela "1/0/00") y la fecha comodín "1/1/04" en firstorder y lastorder.

3\. Duplicados: filas exactas, custid repetidos (cuántos id y cuántas filas) y filas idénticas ignorando custid. Exporta las filas de custid duplicado a reportes/01b\_custid\_duplicados.csv.

4\. Ruido estructural: firstorder anterior a created; lastorder anterior a firstorder; tasas fuera de \[0,100]; emailclickrate mayor que emailopentate; avgordersize = 0; clientes con numberofemails = 0 y su tasa de retención.

5\. Conteo de ceros por variable de razón, separando ceros reales de ceros estructurales (tasas con numberofemails = 0).

6\. Construye el diccionario de datos con: nombre, tipo pandas, escala de Stevens, unidad, cero absoluto (sí/no y significado), % de pérdida, mecanismo de pérdida previsto (MCAR/MAR/MNAR), tratamiento previsto y veredicto de fuga. Exporta reportes/01\_diccionario\_datos.csv y reportes/01\_auditoria\_forense\_inicial.csv.

7\. Genera una matriz de nulidad (incluyendo los nulos ocultos ya convertidos a NaN) en reportes/figuras/01\_matriz\_nulidad.png con el estilo institucional.

8\. Imprime un informe ejecutivo en consola. Ejecuta: python scripts/01\_auditoria\_forense.py



Resultado: Se generaron los archivos 01b\_Custid\_duplicados.csv, 01\_diccionario\_datos.csv, 01\_auditoria\_forense\_inicial.csv, 01\_matriz\_nulidad.png



\## Directiva 4 - Normalidad

Fecha y hora: 2026-12-04 12:24

Prompt enviado: Crea scripts/02\_normalidad.py y ejecútalo. Para cada variable cuantitativa:

1\. Calcula n, media, mediana, desviación estándar, asimetría y curtosis de exceso (Fisher).

2\. Prueba principal D'Agostino-Pearson (scipy.stats.normaltest) sobre las 29,820 observaciones; reporta estadístico K² y valor p.

3\. Prueba complementaria Shapiro-Wilk sobre una muestra aleatoria de 5,000 (random\_state=42), declarando que Shapiro pierde validez con n > 5,000.

4\. Gráfico Q-Q individual por variable (scipy.stats.probplot), figura de 12 × 12 pulgadas, puntos #002D72, línea de referencia en gris oscuro, sin cuadrícula, etiquetas tamaño 18 en negrita. Guarda reportes/figuras/02\_qq\_<variable>.png.

5\. Histograma de densidad por variable con el mismo estilo (02\_hist\_<variable>.png).

6\. Exporta reportes/02\_normalidad.csv e imprime el dictamen con α = 0.05. Ejecuta: python scripts/02\_normalidad.py



Resultado: Se ejecutaron los scripts y generaron: una tabla resumen en formato .csv llamada 02\_normalidad.csv y los gráficos Q-Q e histogramas de densidad para: numerofemails, emialopentate, emailclickrate, avgordersize y orderfrequency. todos fueron guardados en la carpeta asginad



\## Directiva 5 - Cercos de Turkey

Fecha y hora: 2026-12-04 12:29

Prompt enviado: Crea scripts/03\_outliers\_tukey.py y ejecútalo. Para cada variable cuantitativa calcula Q1, Q3, IQR, cerco inferior (Q1 − 1.5·IQR), cerco superior (Q3 + 1.5·IQR), cercos extremos con 3·IQR, número y porcentaje de outliers moderados y extremos, y la tasa de retención dentro y fuera de los outliers. Genera un diagrama de caja horizontal por variable con el estilo institucional (reportes/figuras/03\_box\_<variable>.png). No elimines ni modifiques datos. Exporta reportes/03\_outliers\_tukey.csv. Ejecuta: python scripts/03\_outliers\_tukey.py



Resultado: Se ejecutaron los scripts satisfactoriamente, creando una tabla resumen de outliers con el método de tuket, y 5 archivos en fomato png cpara gráficos de box para numberofemails, emailopentate, emailclickrate, avgordersize y orderfrequency.



\## Directiva 6 - Homocedasticidad e Independencia

Fecha y hora: 2026-12-04 12:38

Prompt enviado: Crea scripts/04\_homocedasticidad\_independencia.py y ejecútalo. Debe:

1\. Homocedasticidad: para cada variable cuantitativa, pruebas de Levene (center="median") y Bartlett entre los grupos retained = 0 y retained = 1, y también entre ciudades. Reporta estadístico, valor p y razón de varianzas.

2\. Independencia: ajusta con statsmodels un modelo lineal de referencia retained \~ cinco variables cuantitativas y calcula Durbin-Watson de los residuos en tres órdenes: el orden original del archivo, ordenado por fecha created, y barajado con random\_state=42. Grafica la función de autocorrelación (ACF) de los residuos en orden original (04\_acf\_residuos.png).

3\. Multicolinealidad: factor de inflación de la varianza (VIF) de las cinco variables contra el umbral de 5.

4\. Exporta reportes/04\_homocedasticidad.csv, reportes/04\_independencia.csv y reportes/04\_vif.csv, e imprime la decisión de cada prueba. Ejecuta: python scripts/04\_homocedasticidad\_independencia.py



Resultado: Se ejecutaron los scripts correspondientes para homocedasticidad y archivos csv para el registro de resultados para homocedasticidad, independencia, vif y acf\_residuos.



\## Directiva X post 6 entre 7 - Conversión a código lineal en colab

Fecha y hora: 2026-12-04 14:01

Prompt enviado: Convierte scripts/estilo\_unitec.py, 01\_auditoria\_forense.py, 02\_normalidad.py, 03\_outliers\_tukey.py y 04\_homocedasticidad\_independencia.py en bloques de celdas para Google Colab. Reglas: código lineal sin funciones anidadas ni clases; un bloque por script, separado con el comentario "# ===== CELDA X ====="; asume que el DataFrame df ya está cargado y que existe la variable BASE='/content/drive/MyDrive/AN74202'; reemplaza las rutas reportes/ por f'{BASE}/reportes/'; muestra las figuras con plt.show() además de guardarlas. Guarda el resultado en notebooks/celdas\_colab.py y no ejecutes nada.



Resultado: Bloques de celdas ara Google Colab creados exitosamente en formato .py con posiblidad de apertura en formato texto y agregarlos a una celda de Google colab.



\## Directiva 7 - Tablerode auditoría

Fecha y hora: 2026-12-04 15:54

Prompt enviado:Crea scripts/05\_persistencia\_auditoria.py y ejecútalo. Conéctate con credenciales/CREDENCIALES.json y, mediante lotes (batch) de máximo 400 operaciones, carga: la colección auditoria\_diccionario (un documento por variable, ID = nombre de la variable) desde reportes/01\_diccionario\_datos.csv; la colección auditoria\_supuestos con documentos normalidad\_<variable>, tukey\_<variable>, levene\_<variable>, durbin\_watson y vif\_<variable>; y el documento auditoria\_dataset/training\_data con filas, columnas, hash SHA-256 y fecha de ejecución. Convierte tipos numpy a int, float o str nativos antes de escribir. No subas filas de clientes. Imprime el ID del proyecto, documentos escritos y lotes enviados. Ejecuta: python scripts/05\_persistencia\_auditoria.py



Resultados:Se creó y ejecutó 05\_persistencia\_auditoria.py mediante .\\.venv\\Scripts\\python.exe scripts/05\_persistencia\_auditoria.py (código de salida 0).



