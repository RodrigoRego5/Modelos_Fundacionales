# Comparación de modelos tabulares

## Introducción

Pipeline de clasificación binaria para comparar **LightGBM** y **TabPFN** sobre
Framingham, Telco Customer Churn y Default of Credit Card Clients. Los datasets
se configuran mediante YAML y las ejecuciones se registran en MLflow local.

## Estructura del proyecto

```text
streamlit_app.py     # Interfaz: dataset, configuración y resultados
app/
  pipeline.py        # Flujo común y punto de entrada
  batteries.py       # Baterías registradas en MLflow
  dashboard.py       # Adaptador de Streamlit: cargas, YAML e historial
  dashboard_worker.py # Proceso aislado para ejecutar baterías y publicar informes
  comparison.py      # Boxplots por variante y agregados desde MLflow
  partitions.py      # Particiones compartidas y tamaños de entrenamiento
  conditions.py      # Selección de variables y perturbaciones
  config.py          # Lectura de configuraciones
  datasets.py        # Carga, limpieza y partición
  preprocessing.py   # Imputación y codificación
  models.py          # LightGBM y TabPFN
  evaluation.py      # Métricas de clasificación
  tracking.py        # Registro en MLflow
  experiments.py     # Entrenamiento desde matrices
  optimization.py    # Optimización de hiperparámetros y umbral
configs/             # Configuraciones de datasets y baterías en batteries/
data/                # Datasets originales
docs/                # Especificación del pipeline
experiments/         # Notebooks de análisis y experimentación
tests/               # Pruebas del pipeline y de la interfaz
results/streamlit/   # Configuraciones, cargas y progreso locales (excluidos de Git)
mlflow.db            # Base de seguimiento local (excluida de Git)
mlruns/              # Artefactos de MLflow (excluidos de Git)
requirements.txt     # Dependencias
```

Streamlit convierte las selecciones en YAML mediante `dashboard.py` y lanza
`dashboard_worker.py` en un proceso independiente. Este llama a `batteries.py`,
que comparte las particiones entre modelos y delega cada entrenamiento en
`pipeline.py`. El pipeline reutiliza carga, condiciones, preprocesamiento,
optimización, modelos y evaluación, y registra el resultado con `tracking.py`.
Finalmente, `comparison.py` lee los artefactos de MLflow y guarda el informe que
la interfaz muestra. La CLI y los notebooks siguen utilizando el código común.

## Guía de ejecución

Ejecutar desde la raíz del proyecto, con el entorno de Python activado.

### Terminal

```bash
python -m pip install -r requirements.txt
python -m app.pipeline --config configs/telco.yaml --model lightgbm
```

Para cambiar de dataset, seleccionar otro YAML de [configs/](./configs/).
TabPFN requiere conexión y un token en la variable `TABPFN_TOKEN`. En PowerShell:

```powershell
$env:TABPFN_TOKEN = "TU_TOKEN"
python -m app.pipeline --config configs/framingham.yaml --model tabpfn
```

La consola muestra métricas y duración. Para exportar además el resultado a un
archivo, añadir `--output results/resumen.json`.

Consultar los experimentos locales en http://localhost:5000:

```bash
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### Baterías de experimentos

Una batería ejecuta las combinaciones de datasets, modelos, semillas, tamaños y
variantes definidas en un YAML de [configs/batteries/](./configs/batteries/):

```bash
python -m app.batteries --config configs/batteries/baseline.yaml
```

Este ejemplo compara LightGBM y TabPFN en Framingham con tres tamaños y cinco
particiones (30 ejecuciones). Requiere el token de TabPFN indicado arriba.
`train_sizes` admite enteros como número de filas y decimales como fracciones del
entrenamiento disponible: `200` son 200 filas y `1.0` usa todo el entrenamiento.
Los modelos y variantes comparten las mismas particiones; el test se mantiene
fijo al cambiar de tamaño dentro de cada semilla.

Todo se registra en MLflow: una ejecución padre agrupa las ejecuciones hijas y
contiene el plan, el resumen y una tabla de resultados. No hay que indicar un
directorio de salida. Cada invocación crea una batería nueva. El experimento se
define en `tracking.experiment_name` del YAML de la batería; los nombres de sus
ejecuciones se generan automáticamente.

### Optimización del umbral

Además de la optimización de hiperparametros, el pipeline admite un bloque opcional `threshold_optimization`, independiente de `optimization`. Puede ponerse en el YAML del dataset o en una variante de la
batería. En [tuning.yaml](./configs/batteries/tuning.yaml) se activa en `ajustado`:

```yaml
  - name: ajustado
    threshold_optimization:
      scoring: f1
      cv_folds: 3
      random_state: 789
    optimization:
      # Mantener aquí el bloque de hiperparámetros existente.
```

Primero se eligen los hiperparámetros; después se generan probabilidades
out-of-fold del entrenamiento con esos parámetros. Cada fold ajusta su propio
preprocesamiento y aplica las perturbaciones solo a su entrenamiento. Se elige
el umbral que maximiza F1 sobre las probabilidades OOF agrupadas y se entrena
el modelo final con todo el entrenamiento disponible. El test externo se usa
únicamente para la evaluación final. La puntuación OOF es un criterio de selección,
no una estimación independiente del rendimiento tras seleccionar hiperparámetros.
El ajuste de umbral añade `cv_folds` entrenamientos por ejecución que lo active.

### Python

```python
from app.pipeline import run_pipeline

resultado = run_pipeline("configs/telco.yaml", "lightgbm")
metricas = resultado["metrics"]
modelo = resultado["model"]
preprocesador = resultado["preprocessor"]
```

La función acepta una ruta YAML o un diccionario y devuelve los objetos ajustados,
las métricas, los tiempos y los identificadores de MLflow.

## Configuración de datasets

| Configuración | Objetivo | Preparación específica |
| --- | --- | --- |
| [framingham.yaml](./configs/framingham.yaml) | `TenYearCHD` | Imputación de ausentes |
| [telco.yaml](./configs/telco.yaml) | `Churn` | Eliminar `customerID` y convertir `TotalCharges` a número |
| [credit.yaml](./configs/credit.yaml) | `default payment next month` | Leer la cabecera del Excel UCI y eliminar `ID` |

Cada YAML define datos, preprocesamiento, partición, métricas y parámetros de
los modelos. Ejemplo:

```yaml
name: telco_churn
dataset:
  path: data/Telco-Customer-Churn.csv
  target: Churn
  drop_columns: [customerID]
  numeric_columns: [TotalCharges]
preprocessing:
  numerical_missing: median
  categorical_encoding: one_hot
split: {test_size: 0.2, random_state: 42}
evaluation:
  metrics: [roc_auc, f1, accuracy, recall, pr_auc, balanced_accuracy, precision]
models:
  lightgbm: {n_estimators: 200, learning_rate: 0.05, verbosity: -1}
  tabpfn: {}
tracking:
  experiment_name: comparacion_modelos  # Grupo de experimentos en MLflow
  run_name: telco_baseline              # Nombre de la ejecución
```

Las rutas relativas de datos parten de la raíz del proyecto. La imputación y
codificación se ajustan solo con entrenamiento. Para comparar modelos, mantener
los mismos datos, preprocesamiento, semilla y partición.

`numerical_missing` admite `median`, `mean` o `most_frequent`;
`categorical_encoding` admite `one_hot` u `ordinal`. LightGBM usa `n_jobs: -1`
por defecto; se puede limitar el número de hilos en `models.lightgbm`.

En las ejecuciones individuales, `tracking.experiment_name` y
`tracking.run_name` son obligatorios y se toman del YAML del dataset. Cada
ejecución recibe un identificador único, aunque se repita el nombre. MLflow
guarda parámetros, métricas y artefactos en la base local `mlflow.db` y en `mlruns/`.

## Interfaz Streamlit: comparación interactiva

La aplicación [streamlit_app.py](./streamlit_app.py) amplía el proyecto utilizando
las mismas baterías, particiones, preprocesadores, modelos, optimizaciones y métricas.
No implementa un segundo flujo de entrenamiento.

### Puesta en marcha

Desde la raíz del proyecto, con el entorno activado:

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Abrir http://localhost:8501. Para ejecutar comparaciones, definir `TABPFN_TOKEN`
o `TABPFN_API_KEY` en el entorno, o introducir un token en el campo de contraseña
de la aplicación. El token introducido se pasa al proceso de ejecución mediante
su entorno; no se incluye en YAML, planes ni parámetros de MLflow. TabPFN utiliza
el cliente remoto existente y envía al servicio los datos preprocesados; requiere
conectividad y una cuenta con acceso suficiente para la batería seleccionada.

El registro funciona directamente con la base local del proyecto, sin levantar
un servidor MLflow. Para abrir los enlaces del historial en la UI de MLflow,
ejecutar además, en otra terminal desde la raíz:

```bash
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

La dirección de esa UI se puede cambiar en la barra lateral; esto cambia los
enlaces, no el destino del registro.

En Windows, estos comandos seleccionan explícitamente el entorno del proyecto,
incluso si la terminal tiene otro Python o MLflow global en el `PATH`:

```powershell
# Terminal 1: aplicación
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py

# Terminal 2: seguimiento
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

**Error de esquema de MLflow.** Si aparece `found version f4a9b2c7d1e6, but
expected dc11669786a5`, comprobar primero el entorno: en esta instalación la base
es compatible con MLflow **3.18.0** de `.venv`, mientras que el ejecutable global
**3.17.2** rechaza su esquema. Usar el comando explícito anterior; este caso no
requiere migrar la base. `python -m mlflow --version` permite comprobar la versión
del entorno activo. Si en el futuro se actualiza deliberadamente MLflow, revisar
la migración correspondiente y hacer una copia de seguridad antes de modificar
el esquema.

**TabPFN: HTTP 401 / Invalid token.** El servicio ha rechazado la credencial.
Introducir un token vigente en el campo de contraseña, sin comillas ni prefijo
`Bearer`. Este campo tiene prioridad sobre `TABPFN_TOKEN` y `TABPFN_API_KEY`;
se eliminan espacios exteriores al copiarlo. Si se cambia una variable de entorno
en la terminal, hay que reiniciar Streamlit desde esa terminal para que la herede.
La sección de resultados muestra el diagnóstico y las ejecuciones afectadas.
Cambiar tamaños, hiperparámetros o preprocesamiento no corrige un token rechazado.

### 1. Elección del dataset

- **Framingham, Telco Customer Churn o Default of Credit Card Clients**: se leen
  los YAML originales y se conservan sus reglas específicas de preparación.
- **Archivo propio CSV, XLS o XLSX**: permite elegir separador CSV, fila de
  cabecera, variable objetivo y clase positiva. El objetivo debe contener
  exactamente dos clases; la seleccionada se codifica como `1` y la otra como
  `0`. Las filas sin objetivo se excluyen mediante el pipeline común.
- La vista previa permite excluir columnas, convertir columnas a número y
  declarar variables categóricas, incluidos códigos numéricos. Muestra filas
  utilizables, predictores, proporción de positivos y valores ausentes.

Los archivos propios se conservan como CSV normalizados identificados por SHA-256
en `results/streamlit/uploads/`. El nombre original y la correspondencia de clases
se registran como metadatos de la ejecución. No se modifican los datasets originales.

### 2. Configuración de la experimentación

La interfaz empieza con dos variantes: **LightGBM base** (sin optimización ni
perturbaciones) y **TabPFN base**. El tamaño de entrenamiento inicial es únicamente
`1.0` (todo el train disponible), también al añadir variantes. «Añadir variante» crea otro editor independiente;
puedes cambiar su modelo, renombrarlo y eliminarlo. No hay un máximo fijo de
variantes y debe conservarse al menos una. Se permiten varias del mismo modelo,
por ejemplo LightGBM base frente a LightGBM con búsqueda de hiperparámetros.

**Configuración común:** semillas de partición, fracción de test y métricas.
El dataset y su preparación de columnas también son comunes. El nombre de la
batería y el experimento MLflow identifican el conjunto de ejecuciones.

Cada variante tiene su propia configuración:

| Pestaña | Opciones |
| --- | --- |
| Preprocesamiento y variables | Tamaños de entrenamiento, una imputación (`median`, `mean`, `most_frequent`), una codificación (`one_hot`, `ordinal`) y variables: todas, numéricas o categóricas |
| Modelo | LightGBM o TabPFN, controles habituales y parámetros adicionales en YAML |
| Optimización | Búsqueda de hiperparámetros y ajuste del umbral opcionales, con sus propios candidatos, folds, métricas y semillas |
| Robustez | Ruido gaussiano en columnas continuas explícitas, ausentes artificiales y submuestreo de positivos |
| Semillas | Semilla de submuestreo y semilla del modelo |

Para comparar imputaciones, codificaciones o una condición limpia frente a otra
perturbada, crea variantes diferentes. Las opciones de una variante no modifican
las demás. Los nombres deben ser únicos y no vacíos.

Las listas usan comas y punto decimal: `200, 0.5, 1.0` significa 200 filas, la
mitad y todo el entrenamiento disponible. `1` es un número de filas inválido;
para todo el entrenamiento hay que escribir `1.0`. El test es idéntico entre
variantes para cada semilla de partición, incluso con tamaños o semillas de
submuestreo distintos. Con igual tamaño y semilla de submuestreo, también se
comparten las filas seleccionadas de train antes de aplicar las condiciones.

Los parámetros YAML adicionales prevalecen sobre los controles; la semilla
efectiva procede de «Semilla del modelo» de esa variante. El espacio de búsqueda
solo contiene los parámetros del modelo elegido. Las métricas de búsqueda y del
umbral son criterios internos de optimización; las métricas de test se eligen en
el bloque común. La interfaz calcula el total de ejecuciones y de ajustes,
incluidos los folds de ambas optimizaciones.

«Ejecutar comparación» valida toda la matriz antes de entrenar y ejecuta las
variantes secuencialmente. Solo se requiere token si alguna utiliza TabPFN.
Los fallos se registran y la batería continúa. El entrenamiento usa un proceso
separado para aislar el estado global de MLflow entre sesiones; la página muestra
progreso al terminar cada ejecución. Una recarga completa o el cierre de la
pestaña no cancela la batería: sus resultados se recuperan desde el historial.
No hay cancelación ni reanudación automática de baterías parciales.

La escritura de progreso y la actualización de resultados/resumen de MLflow
reintentan los bloqueos temporales de acceso de Windows durante unos tres segundos.
La lectura de progreso conserva el último estado si el archivo está temporalmente
bloqueado. Los errores persistentes se notifican; estos reintentos no repiten
entrenamientos ni solicitudes fallidas de autenticación.

El preprocesamiento y las perturbaciones se ajustan dentro de cada fold usando
solo su entrenamiento; los hiperparámetros se seleccionan antes del umbral y el
test externo se usa únicamente al final.

#### Formato reproducible de variantes

El YAML de batería conserva la compatibilidad con las configuraciones anteriores:
una variante sin `model` sigue cruzándose con todos los modelos de `models`.
Los campos opcionales `train_sizes`, `sampling_seed` y `model_seed` prevalecen
sobre los valores generales de la batería. `model_params` dentro de una variante
es un mapa de parámetros del único `model` seleccionado:

```yaml
name: comparacion_variantes
datasets: [configs/framingham.yaml]
models: [lightgbm, tabpfn]
split_seeds: [10, 20, 30]
train_sizes: [1.0]  # Valor por defecto para variantes que no lo indiquen
sampling_seed: 123
model_seed: 42
tracking:
  experiment_name: streamlit_comparacion
variants:
  - name: LightGBM base
    model: lightgbm
    train_sizes: [200, 1.0]
    model_params: {n_estimators: 400, learning_rate: 0.05}
    optimization: null
    threshold_optimization: null
  - name: TabPFN base
    model: tabpfn
    train_sizes: [200, 1.0]
    model_params: {n_estimators: 4}
  - name: LightGBM alternativo
    model: lightgbm
    train_sizes: [1.0]
    model_seed: 7
    preprocessing: {numerical_missing: mean, categorical_encoding: ordinal}
    model_params: {n_estimators: 200, num_leaves: 15}
```

Este ejemplo genera 15 ejecuciones: tres semillas por cinco combinaciones de
variante y tamaño. La fracción de test y las métricas se toman del YAML del
dataset; no se admiten como ajustes dentro de las variantes.

### 3. Resultados e historial

La interfaz lee `results.csv`, `summary.json` y `plan.json` del run padre de MLflow
y muestra **dos boxplots en paralelo**:

- **Métrica de test seleccionable** entre las elegidas al configurar esa batería.
  Cambiarla no vuelve a entrenar ni depende de las métricas del formulario actual.
- **Tiempo seleccionable** entre duración total, entrenamiento e inferencia, en
  segundos. Cambiarlo actualiza el boxplot, su eje y el PNG descargable sin entrenar.
  Solo se ofrecen tiempos presentes en la batería guardada.

Cada gráfica muestra **una caja vertical por variante**, etiquetada únicamente
con el nombre que le diste. Las cajas usan un color por variante, fondo oscuro,
rejilla tenue y puntos a un lado, con el mismo diseño en Streamlit y los PNG de
MLflow. Cada punto representa una ejecución completada; si una variante tiene
varios tamaños de entrenamiento, se agrupan todos en su caja. En baterías antiguas
también se agrupan los modelos y datasets que compartan el mismo nombre de variante.
La tabla detallada conserva el desglose. La caja muestra Q1, mediana y Q3, y
los bigotes llegan hasta los valores dentro de 1,5 veces el rango intercuartílico.
Los puntos incluyen también los valores atípicos. Con una sola repetición no se puede estimar dispersión;
los boxplots **no son intervalos de confianza**.

Los resultados completados se muestran aunque otra variante falle, incluso si
solo hay variantes de LightGBM. Los fallos pueden dejar distintas semillas y
cantidades de observaciones entre grupos; la interfaz lo advierte y conserva
todos los registros en la tabla. Los tiempos de TabPFN incluyen red y servicio
remoto, mientras que LightGBM se ejecuta localmente.

Se pueden descargar ambos boxplots como PNG, la tabla completa como CSV y el
plan reproducible como JSON. «Tablas y configuración» incluye medias, desviaciones
y recuentos, los tiempos desglosados, los errores y la configuración registrada.

La barra lateral permite consultar las últimas 100 baterías de los experimentos
locales, también las ejecutadas mediante CLI. Los boxplots se construyen a partir
de los resultados guardados, por lo que también funcionan con baterías antiguas
sin gráficas, sin volver a entrenar. Las baterías nuevas guardan además en MLflow
un PNG por métrica y por tipo de tiempo (duración, entrenamiento e inferencia);
si falla la generación de ese informe,
los resultados de entrenamiento siguen disponibles.

#### Qué mide cada tiempo

| Selector | Campo registrado | Alcance |
| --- | --- | --- |
| Entrenamiento | `training_seconds` | Solo la llamada `fit` del modelo final, después de las búsquedas |
| Inferencia | `inference_seconds` | Suma de `predict` y `predict_proba` sobre test, llamadas consecutivas sin calentamiento |
| Duración total | `duration_seconds` | Carga, partición, preparación, inicialización, búsqueda de hiperparámetros, ajuste de umbral, entrenamiento final, inferencia, evaluación y parte del registro |

La duración termina antes de escribir predicciones y el resumen final; tampoco
incluye la generación de gráficas, la planificación de la batería ni todo MLflow.
Es el mismo cronómetro del pipeline anterior a la reorganización de Streamlit.
No se debe interpretar como duración de la batería ni como tiempo de entrenamiento.

Activar el ajuste de umbral con tres folds añade tres ajustes y sus predicciones
OOF; ese coste figura en `threshold_search_seconds`, dentro de la duración total,
y no en el entrenamiento final. La búsqueda de hiperparámetros tiene su propio
`search_seconds`. El resto de tiempos por fase se conserva en la tabla completa.

En TabPFN remoto, `fit` envía los datos al servicio y espera a que termine esa
fase. El cliente instalado documenta que, con el modo predeterminado
`fit_preprocessors`, parte del trabajo del modelo se realiza durante la predicción.
Así, un `fit` más rápido no implica menor duración total. La primera construcción
del cliente también puede costar más por sus importaciones e inicialización.
Las latencias del servidor y la red no se desglosan en los registros actuales.

En LightGBM, `n_jobs: -1` usa todos los hilos disponibles, lo que puede añadir
sobrecoste para datasets pequeños. Para investigar rendimiento, comparar los
mismos datos, semilla, parámetros, tamaños y opciones de optimización, y repetir
la medida con distintos números de hilos. La carga de la máquina y del servicio
remoto no se registra, por lo que no permite atribuir con certeza una variación
histórica de tiempo a una sola causa.

### Integración, artefactos y pruebas

| Archivo | Responsabilidad |
| --- | --- |
| [streamlit_app.py](./streamlit_app.py) | Tres secciones, historial, lanzamiento y seguimiento |
| [app/dashboard.py](./app/dashboard.py) | Adaptación a YAML, cargas propias, variantes y lectura de MLflow |
| [app/dashboard_worker.py](./app/dashboard_worker.py) | Ejecución aislada mediante `run_battery` y generación del informe |
| [app/comparison.py](./app/comparison.py) | Boxplots, agregación y compatibilidad de pares anteriores |
| [app/batteries.py](./app/batteries.py) | Variantes independientes, particiones comunes y callback `on_progress` |

Cada envío guarda configuraciones compatibles con la CLI en
`results/streamlit/<id>/dataset.yaml` y `battery.yaml`, junto con metadatos,
progreso y registro de ejecución. Para repetirlo se puede usar
`python -m app.batteries --config results/streamlit/<id>/battery.yaml`, sustituyendo
`<id>` por el directorio correspondiente. Hay que conservar los archivos de datos
referenciados; el plan JSON describe el experimento pero no contiene el dataset.

Además de los artefactos habituales, el padre guarda `dashboard/` con la
configuración enviada y los metadatos, y `comparison/` con las gráficas,
`aggregate.csv` y las notas metodológicas. `paired_differences.csv` se conserva
para los pares LightGBM/TabPFN de las baterías del formato anterior; puede estar
vacío en comparaciones de variantes independientes. Los datos
cargados permanecen en el almacenamiento local; no se adjuntan como artefactos
a MLflow. `results/` sigue excluido de Git.

Las nuevas pruebas [test_dashboard.py](./tests/test_dashboard.py) y
[test_streamlit_app.py](./tests/test_streamlit_app.py) verifican cargas, variantes,
coste de validación cruzada, test común, configuraciones y semillas independientes,
fallos parciales, MLflow, gestión de variantes y selección de métricas en Streamlit:

```bash
python -m unittest discover -s tests -v
```

Las pruebas de integración usan LightGBM y MLflow reales con almacenamiento
temporal. Sustituyen únicamente el cliente remoto de TabPFN por un estimador local
controlado para no necesitar credenciales ni consumir llamadas; no certifican
conectividad, cuotas ni resultados del servicio remoto.
