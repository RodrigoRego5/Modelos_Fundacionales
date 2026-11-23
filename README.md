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
  comparison.py      # Pares comparables, agregados y gráficas desde MLflow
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

| Bloque | Opciones |
| --- | --- |
| Diseño | Semillas de partición, fracción de test y métricas |
| Preprocesamiento y variables | Tamaños de entrenamiento, una o varias imputaciones (`median`, `mean`, `most_frequent`) y codificaciones (`one_hot`, `ordinal`) |
| Variables | Todas, solo numéricas o solo categóricas, respetando las declaraciones del dataset |
| Modelos | Controles habituales de LightGBM y TabPFN y parámetros adicionales en YAML |
| Hiperparámetros | Búsqueda aleatoria acotada por modelo, espacios editables, candidatos, folds, métrica y semilla |
| Umbral | F1 o recall con precisión mínima, folds y semilla independientes |
| Robustez | Ruido gaussiano en columnas continuas explícitas, ausentes artificiales, submuestreo de positivos y referencia limpia opcional |
| Reproducibilidad | Semillas de submuestreo y modelo, nombre de batería y experimento MLflow |

Las listas usan comas como separadores y punto decimal: `200, 0.5, 1.0` significa
200 filas, la mitad y todo el entrenamiento disponible, respectivamente. `1` es
un número de filas inválido; para usar todo el entrenamiento hay que escribir
`1.0`. El test queda fijo dentro de cada semilla al variar el tamaño de train.

Las imputaciones, codificaciones y condiciones seleccionadas forman variantes
de una misma batería. La interfaz muestra tanto el número de ejecuciones finales
como los ajustes adicionales de validación cruzada. Los parámetros YAML adicionales
prevalecen sobre los controles; la semilla efectiva de cada modelo siempre procede
de «Semilla de los modelos», como en las baterías existentes. La búsqueda necesita
un espacio para cada uno de los dos modelos.

«Ejecutar comparación» valida toda la matriz antes de entrenar y ejecuta
LightGBM y TabPFN secuencialmente sobre las mismas particiones. Los fallos de un
modelo se registran y la batería continúa. El entrenamiento usa un proceso
separado para aislar el estado global de MLflow entre sesiones de Streamlit;
la página muestra progreso al terminar cada ejecución. Una recarga completa o
el cierre de la pestaña no cancela la batería: sus resultados se recuperan desde
el historial. No hay cancelación ni reanudación automática de baterías parciales.

La escritura de progreso y la actualización de resultados/resumen de MLflow
reintentan los bloqueos temporales de acceso de Windows durante unos tres segundos.
La lectura de progreso conserva el último estado si el archivo está temporalmente
bloqueado. Los errores persistentes se siguen notificando; estos reintentos no
repiten entrenamientos ni solicitudes fallidas de autenticación.

La optimización conserva el protocolo existente: preprocesamiento y perturbaciones
se ajustan dentro de cada fold usando solo su entrenamiento; los hiperparámetros
se seleccionan antes del umbral y el test externo se usa únicamente al final.

### 3. Resultados e historial

La interfaz lee `results.csv`, `summary.json` y `plan.json` del run padre de MLflow.
El informe incluye:

- **Métricas de test** por modelo, variante y tamaño, con media y desviación
  estándar entre semillas.
- **Tiempos** de entrenamiento, inferencia, preprocesamiento, búsqueda de
  hiperparámetros, búsqueda de umbral y duración total.
- **Diferencias pareadas TabPFN − LightGBM** sobre la misma partición y variante.
- Tabla agregada, tabla completa con errores y estados, descarga CSV, plan JSON
  y gráficas PNG de alta resolución, generadas con Seaborn y Matplotlib.

Solo se comparan pares completados de ambos modelos. Si uno falla, su pareja se
excluye de los agregados comparativos, pero ambos registros permanecen en la tabla
completa. No se mezclan tamaños ni variantes. Las barras muestran dispersión entre
semillas, **no intervalos de confianza**; con una sola semilla no se estima
dispersión. Los tiempos de TabPFN incluyen red y servicio remoto, mientras que
LightGBM se ejecuta localmente. La duración total incluye carga y optimización,
pero no todo el coste de escritura de artefactos.

La barra lateral permite consultar las últimas 100 baterías de los experimentos
locales, también las ejecutadas mediante CLI. Para una batería anterior sin
gráficas, «Generar gráficas de esta batería y guardarlas en MLflow» crea el informe
a partir de sus resultados, sin volver a entrenar. Las baterías nuevas de Streamlit
guardan el informe automáticamente; si falla su generación, los resultados de
entrenamiento siguen disponibles.

### Integración, artefactos y pruebas

| Archivo | Responsabilidad |
| --- | --- |
| [streamlit_app.py](./streamlit_app.py) | Tres secciones, historial, lanzamiento y seguimiento |
| [app/dashboard.py](./app/dashboard.py) | Adaptación a YAML, cargas propias, variantes y lectura de MLflow |
| [app/dashboard_worker.py](./app/dashboard_worker.py) | Ejecución aislada mediante `run_battery` y generación del informe |
| [app/comparison.py](./app/comparison.py) | Emparejado, agregación y gráficas desde resultados persistidos |
| [app/batteries.py](./app/batteries.py) | Motor existente, ampliado con el callback opcional `on_progress` |

Cada envío guarda configuraciones compatibles con la CLI en
`results/streamlit/<id>/dataset.yaml` y `battery.yaml`, junto con metadatos,
progreso y registro de ejecución. Para repetirlo se puede usar
`python -m app.batteries --config results/streamlit/<id>/battery.yaml`, sustituyendo
`<id>` por el directorio correspondiente. Hay que conservar los archivos de datos
referenciados; el plan JSON describe el experimento pero no contiene el dataset.

Además de los artefactos habituales, el padre guarda `dashboard/` con la
configuración enviada y los metadatos, y `comparison/` con las gráficas,
`aggregate.csv`, `paired_differences.csv` y las notas metodológicas. Los datos
cargados permanecen en el almacenamiento local; no se adjuntan como artefactos
a MLflow. `results/` sigue excluido de Git.

Las nuevas pruebas [test_dashboard.py](./tests/test_dashboard.py) y
[test_streamlit_app.py](./tests/test_streamlit_app.py) verifican cargas, variantes,
coste de validación cruzada, pares incompletos, MLflow e interacción con Streamlit:

```bash
python -m unittest discover -s tests -v
```

Las pruebas de integración usan LightGBM y MLflow reales con almacenamiento
temporal. Sustituyen únicamente el cliente remoto de TabPFN por un estimador local
controlado para no necesitar credenciales ni consumir llamadas; no certifican
conectividad, cuotas ni resultados del servicio remoto.
