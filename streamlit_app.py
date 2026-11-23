"""Interfaz de comparación. Ejecutar: streamlit run streamlit_app.py."""

import json
import os
import subprocess
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import streamlit as st
import yaml
from mlflow import MlflowClient

from app.comparison import LABELS, aggregate_results, log_comparison, paired_results
from app.conditions import select_features
from app.config import load_config, validate_config
from app.dashboard import (
    DATASETS, TRACKING_URI, estimate_fits, list_batteries, make_variants,
    parse_mapping, parse_numbers, persist_upload, read_battery, read_progress, read_upload,
    save_request, tabpfn_auth_failed,
)
from app.datasets import PROJECT_ROOT, load_data, prepare_data, resolve_data_path
from app.evaluation import METRIC_NAMES


st.set_page_config(page_title="Comparación de modelos tabulares", page_icon="📊", layout="wide")


@st.cache_data(show_spinner=False)
def builtin_data(config, modified):
    return load_data(config)


@st.cache_data(show_spinner=False)
def uploaded_data(content, filename, separator, header):
    return read_upload(content, filename, separator, header)


@st.cache_data(ttl=15, show_spinner=False)
def saved_results(run_id):
    table, summary, plan = read_battery(run_id)
    client = MlflowClient(tracking_uri=TRACKING_URI)
    images = {}
    with TemporaryDirectory() as directory:
        for artifact in client.list_artifacts(run_id, "comparison"):
            if artifact.path.endswith(".png"):
                path = client.download_artifacts(run_id, artifact.path, directory)
                images[Path(artifact.path).stem] = Path(path).read_bytes()
    return table, summary, plan, images


def dataset_section():
    st.header("1. Elección del dataset")
    choice = st.selectbox("Dataset", [*DATASETS, "Cargar archivo propio"])
    metadata = {"source": choice}
    upload_frame = None
    key = choice
    if choice in DATASETS:
        config = load_config(PROJECT_ROOT / DATASETS[choice])
        path = resolve_data_path(config)
        frame = builtin_data(config, path.stat().st_mtime_ns)
    else:
        uploaded = st.file_uploader("Dataset de clasificación binaria", type=["csv", "xls", "xlsx"])
        with st.expander("Opciones de lectura"):
            separator = st.selectbox("Separador CSV", [",", ";", "\t", "|"],
                                     format_func=lambda value: "Tabulador" if value == "\t" else value)
            header = st.number_input("Fila de cabecera (0 = primera fila)", 0, 100, 0)
        if uploaded is None:
            st.info("Carga un archivo para configurar el objetivo. Puedes consultar baterías anteriores en la barra lateral.")
            return None
        frame = uploaded_data(uploaded.getvalue(), uploaded.name, separator, header)
        key = uploaded.file_id
        target = st.selectbox("Variable objetivo", frame.columns, index=len(frame.columns) - 1, key=f"target_{key}")
        labels = frame[target].dropna().unique().tolist()
        if len(labels) != 2:
            st.error("El objetivo debe tener exactamente dos clases; el pipeline actual es de clasificación binaria.")
            return None
        positive = st.selectbox("Clase positiva (se codificará como 1)", labels, index=1, key=f"positive_{key}_{target}")
        metadata.update(filename=uploaded.name, target=target,
                        positive_class=str(positive), negative_class=str(next(v for v in labels if v != positive)))
        upload_frame = (frame, target, positive)
        frame = frame.copy()
        frame[target] = frame[target].map({label: int(label == positive) for label in labels})
        config = {
            "name": "dataset_usuario", "dataset": {"path": "uploaded.csv", "target": target},
            "preprocessing": {"numerical_missing": "median", "categorical_encoding": "one_hot"},
            "split": {"test_size": 0.2, "random_state": 42},
            "evaluation": {"metrics": ["roc_auc", "f1", "balanced_accuracy", "average_precision"]},
            "models": {"lightgbm": {}, "tabpfn": {}},
            "tracking": {"experiment_name": "streamlit_comparacion", "run_name": "dataset_usuario"},
        }
    predictors = [column for column in frame if column != config["dataset"]["target"]]
    with st.expander("Vista previa y preparación de columnas"):
        st.caption(f"Objetivo: {config['dataset']['target']} · Los ausentes en el objetivo se excluyen antes de dividir.")
        config["dataset"]["drop_columns"] = st.multiselect(
            "Columnas a excluir (por ejemplo, identificadores)", predictors,
            default=config["dataset"].get("drop_columns", []), key=f"drop_{key}")
        retained = [column for column in predictors if column not in config["dataset"]["drop_columns"]]
        config["dataset"]["numeric_columns"] = st.multiselect(
            "Convertir texto a número", retained,
            default=[c for c in config["dataset"].get("numeric_columns", []) if c in retained], key=f"numeric_{key}")
        config["features"] = {"categorical_columns": st.multiselect(
            "Tratar como categóricas (incluidos códigos numéricos)", retained,
            default=[c for c in config.get("features", {}).get("categorical_columns", []) if c in retained],
            key=f"categorical_{key}")}
        st.dataframe(frame.head(12), hide_index=True, width="stretch")
    X, y = prepare_data(frame, config)
    columns = st.columns(4)
    columns[0].metric("Filas utilizables", f"{len(y):,}")
    columns[1].metric("Predictores", X.shape[1])
    columns[2].metric("Clase positiva", f"{y.mean():.1%}")
    columns[3].metric("Valores ausentes en X", f"{X.isna().mean().mean():.1%}")
    dropped = len(frame) - len(y)
    if dropped:
        st.caption(f"Se excluirán {dropped} filas sin objetivo.")
    return config, X, upload_frame, metadata


def configuration_section(config, X):
    st.header("2. Configuración de la experimentación")
    st.caption("LightGBM y TabPFN compartirán particiones, tamaños y condiciones. El test se reserva para la evaluación final.")
    left, right = st.columns(2)
    seeds_text = left.text_input("Semillas de partición", "10, 20, 30")
    config["split"]["test_size"] = right.slider("Fracción de test", 0.1, 0.5, 0.2, 0.05)
    metrics = st.multiselect("Métricas a comparar", METRIC_NAMES,
                            default=["roc_auc", "f1", "balanced_accuracy", "average_precision"],
                            format_func=lambda value: LABELS[value])
    with st.expander("Preprocesamiento y variables", expanded=True):
        sizes_text = st.text_input("Tamaños de entrenamiento", "200, 0.5, 1.0",
                                   help="Enteros = filas; decimales = fracción del entrenamiento disponible. Usa 1.0 para todo.")
        left, right = st.columns(2)
        imputations = left.multiselect("Imputación numérica", ["median", "mean", "most_frequent"], default=["median"])
        encodings = right.multiselect("Codificación categórica", ["one_hot", "ordinal"], default=["one_hot"])
        config["features"]["mode"] = st.selectbox("Variables incluidas", ["all", "numeric", "categorical"],
                                                 format_func=lambda x: {"all": "Todas", "numeric": "Numéricas", "categorical": "Categóricas"}[x])
        st.caption("Se cruzan todas las imputaciones y codificaciones seleccionadas. Cada ajuste aprende su preprocesamiento solo con train.")
    with st.expander("Parámetros de los modelos"):
        left, right = st.columns(2)
        original = config.get("models", {}).get("lightgbm", {})
        with left:
            st.markdown("**LightGBM**")
            lightgbm = {
                "n_estimators": st.number_input("Árboles", 1, 10000, int(original.get("n_estimators", 200))),
                "learning_rate": st.number_input("Learning rate", 0.001, 1.0, float(original.get("learning_rate", 0.05)), format="%.3f"),
                "num_leaves": st.number_input("Número de hojas", 2, 4096, 31),
                "max_depth": st.number_input("Profundidad máxima (-1 = sin límite)", -1, 100, -1),
                "n_jobs": st.number_input("Hilos (-1 = todos)", -1, 128, -1),
                "verbosity": -1,
            }
            lgb_extra = st.text_area("Otros parámetros LightGBM (YAML)", "{}", key="lgb_extra")
        with right:
            st.markdown("**TabPFN · servicio remoto**")
            tabpfn = {
                "n_estimators": st.number_input("Estimadores del ensemble", 1, 64, 4),
                "softmax_temperature": st.number_input("Temperatura softmax", 0.01, 10.0, 0.9),
                "balance_probabilities": st.checkbox("Equilibrar probabilidades"),
                "average_before_softmax": st.checkbox("Promediar antes de softmax"),
            }
            tab_extra = st.text_area("Otros parámetros TabPFN (YAML)", "{}", key="tab_extra")
            st.caption("Las semillas se controlan en el bloque de reproducibilidad. Los parámetros YAML adicionales prevalecen sobre los controles.")
    optimization = None
    threshold = None
    with st.expander("Optimización de hiperparámetros y umbral"):
        tune_params = st.checkbox("Optimizar hiperparámetros")
        if tune_params:
            left, middle, right = st.columns(3)
            n_iter = left.number_input("Candidatos por modelo (máximo)", 1, 100, 4)
            cv_folds = middle.number_input("Folds de hiperparámetros", 2, 10, 3)
            scoring = right.selectbox("Métrica de búsqueda", METRIC_NAMES, format_func=lambda value: LABELS[value])
            space_text = st.text_area("Espacios de búsqueda por modelo (YAML)",
                "lightgbm:\n  num_leaves: [15, 31]\n  learning_rate: [0.03, 0.1]\n"
                "tabpfn:\n  softmax_temperature: [0.7, 0.9]\n  balance_probabilities: [false, true]", height=180)
            optimization = {"n_iter": n_iter, "cv_folds": cv_folds, "scoring": scoring,
                            "random_state": st.number_input("Semilla de búsqueda", 0, 2**32 - 1, 456),
                            "param_distributions": parse_mapping(space_text, "Espacios de búsqueda")}
        tune_threshold = st.checkbox("Optimizar umbral con probabilidades out-of-fold")
        if tune_threshold:
            left, middle, right = st.columns(3)
            threshold = {"scoring": left.selectbox("Objetivo del umbral", ["f1", "recall"]),
                         "cv_folds": middle.number_input("Folds de umbral", 2, 10, 3),
                         "random_state": right.number_input("Semilla de umbral", 0, 2**32 - 1, 789)}
            if threshold["scoring"] == "recall":
                threshold["min_precision"] = st.slider("Precisión mínima OOF", 0.01, 1.0, 0.30, 0.01)
        st.caption("La búsqueda usa únicamente train. Si se activan ambas opciones, primero se ajustan hiperparámetros y después el umbral.")
    perturbation = None
    clean_reference = False
    with st.expander("Ruido y robustez"):
        if st.checkbox("Aplicar perturbaciones al entrenamiento"):
            selected = select_features(X, config["features"])
            left, right = st.columns(2)
            noise = left.number_input("Ruido gaussiano (× desviación estándar de train)", 0.0, 5.0, 0.1, 0.05)
            noise_columns = right.multiselect("Variables continuas a perturbar", selected.select_dtypes(include="number").columns)
            missing = left.slider("Fracción de ausentes artificiales", 0.0, 0.9, 0.0, 0.05)
            positives = right.slider("Fracción de positivos conservada", 0.05, 1.0, 1.0, 0.05)
            perturbation = {"numeric_noise_std": noise, "noise_columns": noise_columns,
                            "missing_fraction": missing, "positive_keep_fraction": positives,
                            "seed": st.number_input("Semilla de perturbación", 0, 2**32 - 1, 123)}
            clean_reference = st.checkbox("Incluir también una variante limpia", value=True)
            st.caption("El ruido y los ausentes se aplican solo a train, también dentro de cada fold; test y validación permanecen intactos.")
    with st.expander("Reproducibilidad y MLflow"):
        left, right = st.columns(2)
        sampling_seed = left.number_input("Semilla de submuestreo", 0, 2**32 - 1, 123)
        model_seed = right.number_input("Semilla de los modelos", 0, 2**32 - 1, 42)
        experiment = left.text_input("Experimento MLflow", "streamlit_comparacion")
        name = right.text_input("Nombre de la batería", "comparacion_interactiva")
    config["evaluation"]["metrics"] = metrics
    config["models"] = {"lightgbm": {**lightgbm, **parse_mapping(lgb_extra, "LightGBM")},
                        "tabpfn": {**tabpfn, **parse_mapping(tab_extra, "TabPFN")}}
    # Las opciones desactivadas no heredan ajustes ocultos del YAML original.
    for field in ("optimization", "threshold_optimization", "perturbation"):
        config.pop(field, None)
    config["tracking"] = {"experiment_name": experiment, "run_name": name}
    variants = make_variants(imputations, encodings, perturbation=perturbation,
                             clean_reference=clean_reference, optimization=optimization, threshold=threshold)
    for variant in variants:
        validate_config({**config, **{k: v for k, v in variant.items() if k != "name"}})
    if optimization and set(optimization["param_distributions"]) != {"lightgbm", "tabpfn"}:
        raise ValueError("Indica espacios de búsqueda para LightGBM y TabPFN.")
    battery = {"name": name, "datasets": [], "models": ["lightgbm", "tabpfn"],
               "split_seeds": parse_numbers(seeds_text, seeds=True), "train_sizes": parse_numbers(sizes_text),
               "sampling_seed": sampling_seed, "model_seed": model_seed,
               "variants": variants, "tracking": {"experiment_name": experiment}}
    return config, battery


def launch(config, battery, upload_frame, metadata, token):
    config = deepcopy(config)
    if upload_frame:
        frame, target, positive = upload_frame
        config["dataset"]["path"] = persist_upload(frame, target, positive).as_posix()
    path = save_request(config, battery, metadata=metadata)
    environment = os.environ.copy()
    environment["PYTHONIOENCODING"] = "utf-8"
    if token.strip():
        environment["TABPFN_TOKEN"] = token.strip()
    # MLflow mantiene estado global: cada batería usa su propio proceso.
    with (path.parent / "worker.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", "-m", "app.dashboard_worker", "--config", str(path)],
            cwd=PROJECT_ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    st.session_state["active_job"] = {"process": process, "directory": str(path.parent)}
    st.session_state.pop("last_progress", None)


def history_sidebar():
    with st.sidebar:
        st.subheader("Historial MLflow")
        st.caption("Últimas 100 baterías de todos los experimentos locales.")
        try:
            runs = list_batteries()
            if runs:
                by_id = {run.info.run_id: run for run in runs}
                def label(run_id):
                    run = by_id[run_id]
                    date = datetime.fromtimestamp(run.info.start_time / 1000).strftime("%d/%m %H:%M")
                    return f"{date} · {run.info.run_name} · {run.info.status} · {run_id[:6]}"
                selected = st.selectbox("Batería guardada", list(by_id), format_func=label)
                if st.button("Consultar resultados", width="stretch"):
                    st.session_state["result_run_id"] = selected
                    saved_results.clear()
            else:
                st.caption("Todavía no hay baterías registradas.")
        except Exception as error:
            st.warning(f"No se pudo consultar MLflow: {error}")
        if st.button("Actualizar historial", width="stretch"):
            saved_results.clear()
            st.rerun()
        st.text_input("Dirección de la UI de MLflow", "http://localhost:5000", key="mlflow_ui")
        st.caption("La UI de MLflow es opcional. El registro utiliza la base local del proyecto.")


@st.fragment(run_every=1)
def monitor_job():
    job = st.session_state.get("active_job")
    if job is None:
        return
    directory = Path(job["directory"])
    progress_path = directory / "progress.json"
    progress = read_progress(progress_path, job.get("progress"))
    job["progress"] = progress
    total = progress.get("total", 0)
    finished = progress.get("completed", 0) + progress.get("failed", 0)
    label = {"validating": "Validando toda la batería…", "running": "Ejecutando modelos…",
             "reporting": "Generando informe en MLflow…", "finished": "Batería terminada", "error": "La ejecución se ha detenido"}[progress["state"]]
    st.progress(finished / total if total else 0, text=f"{label} {finished}/{total}")
    if progress.get("run_id"):
        st.caption(f"Run padre: {progress['run_id']} · {progress.get('failed', 0)} fallos")
    if job["process"].poll() is not None:
        # El proceso puede haber escrito el estado final entre la lectura y poll().
        progress = read_progress(progress_path, progress)
        st.session_state["last_progress"] = progress
        if progress.get("run_id"):
            st.session_state["result_run_id"] = progress["run_id"]
        if progress["state"] not in {"finished", "error"}:
            st.session_state["last_progress"]["error"] = "El proceso terminó antes de completar la batería; consulta el registro local."
        st.session_state["last_log"] = str(directory / "worker.log")
        st.session_state.pop("active_job")
        saved_results.clear()
        st.rerun()


def results_section():
    st.header("3. Resultados")
    monitor_job()
    progress = st.session_state.get("last_progress", {})
    if progress.get("error"):
        st.error(progress["error"])
    if progress.get("warning"):
        st.warning(progress["warning"])
    if st.session_state.get("last_log"):
        with st.expander("Registro de la última ejecución"):
            log = Path(st.session_state["last_log"]).read_text(encoding="utf-8", errors="replace")
            st.code(log[-20000:], language="text")
    run_id = st.session_state.get("result_run_id")
    if not run_id:
        st.info("Ejecuta una batería o selecciona una anterior en el historial para ver la comparación.")
        return
    try:
        table, summary, plan, images = saved_results(run_id)
    except Exception as error:
        st.warning(f"Todavía no se pueden leer los artefactos de esta batería: {error}")
        return
    st.subheader(plan["battery"]["name"])
    st.caption(f"Resultados guardados · {', '.join(sorted(table['dataset'].unique()))} · Run {run_id}")
    paired = paired_results(table)
    columns = st.columns(4)
    columns[0].metric("Ejecuciones previstas", summary["total"])
    columns[1].metric("Completadas", summary["completed"])
    columns[2].metric("Fallidas", summary["failed"])
    columns[3].metric("Pares comparables", len(paired) // 2)
    base_url = st.session_state.get("mlflow_ui", "http://localhost:5000").rstrip("/")
    if base_url.startswith(("http://", "https://")):
        st.link_button("Abrir batería en MLflow", f"{base_url}/#/experiments/{summary['experiment_id']}/runs/{run_id}")
    if summary["failed"] or len(paired) != summary["completed"]:
        st.warning("La comparación utiliza solo pares completados de ambos modelos. La tabla conserva también los fallos y ejecuciones sin pareja.")
    if tabpfn_auth_failed(table):
        st.error("TabPFN ha rechazado el token (HTTP 401). Introduce un token vigente en el campo de contraseña "
                 "y vuelve a ejecutar la comparación. Ese campo tiene prioridad sobre las variables de entorno. "
                 "Si cambias TABPFN_TOKEN en una terminal, reinicia Streamlit desde esa terminal.")
    failures = table.loc[table["status"].eq("failed")]
    if not failures.empty:
        with st.expander("Detalle de las ejecuciones fallidas", expanded=True):
            columns = [name for name in ("model", "variant", "split_seed", "n_train_selected", "error") if name in failures]
            st.dataframe(failures[columns], hide_index=True, width="stretch")
    if summary.get("pending") or summary.get("running") or summary.get("interrupted"):
        st.info("Esta batería está incompleta. Actualiza el historial para consultar su progreso.")
    st.caption("Media ± desviación estándar entre semillas, no intervalos de confianza. Los tamaños y variantes se muestran por separado. Con una sola semilla no hay estimación de dispersión.")
    if not images and not paired.empty:
        if st.button("Generar gráficas de esta batería y guardarlas en MLflow"):
            try:
                with st.spinner("Generando informe a partir de los artefactos existentes…"):
                    log_comparison(run_id)
                saved_results.clear()
                st.rerun()
            except Exception as error:
                st.error(f"No se pudo generar el informe: {error}")
    tabs = st.tabs(["Métricas", "Tiempos", "Diferencias pareadas", "Tabla y configuración"])
    for tab, key in zip(tabs[:3], ["metrics", "timings", "paired_differences"]):
        with tab:
            if key in images:
                st.image(images[key], width="stretch")
                st.download_button("Descargar gráfica PNG", images[key], f"{run_id}_{key}.png", "image/png", key=f"download_{key}")
            else:
                st.info("No hay una gráfica guardada para esta batería. Puedes consultar los datos en la tabla; las baterías nuevas generan el informe automáticamente.")
            if key == "timings":
                st.caption("TabPFN utiliza un servicio remoto: sus tiempos incluyen red y servicio. LightGBM se ejecuta localmente. La duración total incluye optimización y preparación, pero no todo el registro de artefactos.")
    with tabs[3]:
        st.markdown("**Resumen de pares completos**")
        st.dataframe(aggregate_results(paired), hide_index=True, width="stretch")
        st.markdown("**Todas las ejecuciones**")
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Descargar resultados CSV", table.to_csv(index=False).encode("utf-8"),
                           f"{run_id}_results.csv", "text/csv")
        st.download_button("Descargar plan reproducible JSON", json.dumps(plan, ensure_ascii=False, indent=2),
                           f"{run_id}_plan.json", "application/json")
        with st.expander("Configuración registrada"):
            st.json(plan["battery"])


def main():
    st.title("Comparación de modelos tabulares")
    st.caption("TabPFN y LightGBM · experimentación reproducible · seguimiento con MLflow")
    history_sidebar()
    try:
        dataset = dataset_section()
        if dataset:
            config, X, upload_frame, metadata = dataset
            config, battery = configuration_section(config, X)
            count = 2 * len(battery["split_seeds"]) * len(battery["train_sizes"]) * len(battery["variants"])
            st.info(f"{count} ejecuciones finales · {len(battery['variants'])} variantes · {estimate_fits(battery)} ajustes de modelo en total.")
            has_token = any(os.getenv(key, "").strip() for key in ("TABPFN_TOKEN", "TABPFN_API_KEY"))
            token = st.text_input("Token TabPFN (opcional si ya está en el entorno)", type="password", key="tabpfn_token")
            st.caption("El token introducido aquí prevalece sobre el del entorno. Pega únicamente el token, sin comillas ni el prefijo Bearer.")
            st.caption("TabPFN enviará los datos preprocesados a su servicio remoto. El token solo se transmite al proceso de ejecución; no se escribe en configuraciones ni en MLflow.")
            if not (has_token or token.strip()):
                st.info("Configura TABPFN_TOKEN / TABPFN_API_KEY o introduce un token para ejecutar ambos modelos.")
            if st.button("Ejecutar comparación", type="primary", width="stretch",
                         disabled="active_job" in st.session_state or not (has_token or token.strip())):
                launch(config, battery, upload_frame, metadata, token)
                st.rerun()
    except (ValueError, KeyError, OSError, yaml.YAMLError, pd.errors.ParserError) as error:
        st.error(f"Revisa la configuración: {error}")
    results_section()


if __name__ == "__main__":
    main()
