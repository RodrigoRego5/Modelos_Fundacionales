"""Interfaz de comparación. Ejecutar: streamlit run streamlit_app.py."""

import json
import os
import subprocess
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from app.comparison import LABELS, PLOT_TIMINGS, aggregate_results, boxplot_png
from app.batteries import variant_config
from app.conditions import select_features
from app.config import load_config, validate_config
from app.dashboard import (
    DATASETS, count_runs, estimate_fits, list_batteries,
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
    return table, summary, plan


@st.cache_data(show_spinner=False, max_entries=64)
def cached_boxplot(table, column):
    """Boxplot por variante con la etiqueta de la métrica o fase seleccionada."""
    return boxplot_png(table, column)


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


def variant_editor(config, X, variant_id):
    """Las claves estables conservan cada editor al añadir o eliminar variantes."""
    prefix = f"variant_{variant_id}_"
    def key(name):
        return prefix + name

    default_name = {0: "LightGBM base", 1: "TabPFN base"}.get(variant_id, f"Variante {variant_id + 1}")
    variant = {"name": st.text_input("Nombre de la variante", default_name, key=key("name")).strip()}
    model = st.selectbox("Modelo", ["lightgbm", "tabpfn"],
                         index=1 if variant_id == 1 else 0, key=key("model"))
    variant["model"] = model
    tabs = st.tabs(["Preprocesamiento y variables", "Modelo", "Optimización", "Robustez", "Semillas"])
    with tabs[0]:
        sizes_text = st.text_input("Tamaños de entrenamiento", "1.0", key=key("sizes"),
                                  help="Enteros = filas; decimales = fracción de train. Usa 1.0 para todo.")
        left, right = st.columns(2)
        variant["preprocessing"] = {
            "numerical_missing": left.selectbox("Imputación numérica", ["median", "mean", "most_frequent"], key=key("imputation")),
            "categorical_encoding": right.selectbox("Codificación categórica", ["one_hot", "ordinal"], key=key("encoding")),
        }
        variant["features"] = {"mode": st.selectbox(
            "Variables incluidas", ["all", "numeric", "categorical"], key=key("features"),
            format_func=lambda x: {"all": "Todas", "numeric": "Numéricas", "categorical": "Categóricas"}[x])}
        st.caption("Para comparar otro preprocesamiento, añade otra variante.")
    with tabs[1]:
        original = config.get("models", {}).get(model, {})
        left, right = st.columns(2)
        if model == "lightgbm":
            params = {
                "n_estimators": left.number_input("Árboles", 1, 10000, int(original.get("n_estimators", 200)), key=key("trees")),
                "learning_rate": right.number_input("Learning rate", 0.001, 1.0, float(original.get("learning_rate", 0.05)), format="%.3f", key=key("rate")),
                "num_leaves": left.number_input("Número de hojas", 2, 4096, 31, key=key("leaves")),
                "max_depth": right.number_input("Profundidad máxima (-1 = sin límite)", -1, 100, -1, key=key("depth")),
                "n_jobs": left.number_input("Hilos (-1 = todos)", -1, 128, -1, key=key("threads")),
                "verbosity": -1,
            }
        else:
            params = {
                "n_estimators": left.number_input("Estimadores del ensemble", 1, 64, 4, key=key("ensemble")),
                "softmax_temperature": right.number_input("Temperatura softmax", 0.01, 10.0, 0.9, key=key("temperature")),
                "balance_probabilities": left.checkbox("Equilibrar probabilidades", key=key("balance")),
                "average_before_softmax": right.checkbox("Promediar antes de softmax", key=key("average")),
            }
            st.caption("TabPFN utiliza un servicio remoto.")
        extra = st.text_area("Otros parámetros (YAML)", "{}", key=key(f"extra_{model}"))
        st.caption("El YAML prevalece sobre los controles. La semilla efectiva se configura en la pestaña Semillas.")
    optimization = None
    threshold = None
    with tabs[2]:
        if st.checkbox("Optimizar hiperparámetros", key=key("tune")):
            left, middle, right = st.columns(3)
            n_iter = left.number_input("Candidatos (máximo)", 1, 100, 4, key=key("iterations"))
            folds = middle.number_input("Folds de hiperparámetros", 2, 10, 3, key=key("folds"))
            scoring = right.selectbox("Métrica de búsqueda", METRIC_NAMES, format_func=lambda value: LABELS[value], key=key("scoring"))
            default_space = ("num_leaves: [15, 31]\nlearning_rate: [0.03, 0.1]"
                             if model == "lightgbm" else "softmax_temperature: [0.7, 0.9]\nbalance_probabilities: [false, true]")
            space = st.text_area("Espacio de búsqueda (YAML)", default_space, key=key(f"space_{model}"))
            optimization = {"n_iter": n_iter, "cv_folds": folds, "scoring": scoring,
                            "random_state": st.number_input("Semilla de búsqueda", 0, 2**32 - 1, 456, key=key("search_seed"))}
        if st.checkbox("Optimizar umbral con probabilidades out-of-fold", key=key("tune_threshold")):
            left, middle, right = st.columns(3)
            threshold = {
                "scoring": left.selectbox("Objetivo del umbral", ["f1", "recall"], key=key("threshold_scoring")),
                "cv_folds": middle.number_input("Folds de umbral", 2, 10, 3, key=key("threshold_folds")),
                "random_state": right.number_input("Semilla de umbral", 0, 2**32 - 1, 789, key=key("threshold_seed")),
            }
            if threshold["scoring"] == "recall":
                threshold["min_precision"] = st.slider("Precisión mínima OOF", 0.01, 1.0, 0.30, 0.01, key=key("precision"))
        st.caption("Solo se usa train: primero se ajustan hiperparámetros y después el umbral.")
    variant["perturbation"] = {}
    with tabs[3]:
        if st.checkbox("Aplicar perturbaciones al entrenamiento", key=key("perturb")):
            left, right = st.columns(2)
            # Las categorías declaradas no deben ofrecerse como variables continuas.
            numeric = X.select_dtypes(include="number").columns
            categories = config.get("features", {}).get("categorical_columns", [])
            noise_options = [] if variant["features"]["mode"] == "categorical" else [c for c in numeric if c not in categories]
            variant["perturbation"] = {
                "numeric_noise_std": left.number_input("Ruido gaussiano (× desviación estándar de train)", 0.0, 5.0, 0.1, 0.05, key=key("noise")),
                "noise_columns": right.multiselect("Variables continuas a perturbar", noise_options, key=key("noise_columns")),
                "missing_fraction": left.slider("Fracción de ausentes artificiales", 0.0, 0.9, 0.0, 0.05, key=key("missing")),
                "positive_keep_fraction": right.slider("Fracción de positivos conservada", 0.05, 1.0, 1.0, 0.05, key=key("positives")),
                "seed": st.number_input("Semilla de perturbación", 0, 2**32 - 1, 123, key=key("perturb_seed")),
            }
        st.caption("Las perturbaciones afectan solo a train, también dentro de cada fold. Para una referencia limpia, crea otra variante.")
    with tabs[4]:
        left, right = st.columns(2)
        variant["sampling_seed"] = left.number_input("Semilla de submuestreo", 0, 2**32 - 1, 123, key=key("sampling_seed"))
        variant["model_seed"] = right.number_input("Semilla del modelo", 0, 2**32 - 1, 42, key=key("model_seed"))
        st.caption("Con el mismo tamaño y semilla de submuestreo, las variantes reciben las mismas filas de train.")
    # Validar después de dibujar todos los controles para que siempre se puedan corregir.
    variant["train_sizes"] = parse_numbers(sizes_text)
    variant["model_params"] = {**params, **parse_mapping(extra, f"Parámetros de {variant['name']}")}
    if optimization:
        optimization["param_distributions"] = {model: parse_mapping(space, "Espacio de búsqueda")}
    variant["optimization"] = optimization
    variant["threshold_optimization"] = threshold
    return variant


def configuration_section(config, X):
    st.header("2. Configuración de la experimentación")
    st.caption("Cada variante tiene su propia configuración. Todas comparten las semillas de partición, la fracción de test y las métricas.")
    left, right = st.columns(2)
    seeds_text = left.text_input("Semillas de partición", "10, 20, 30")
    config["split"]["test_size"] = right.slider("Fracción de test", 0.1, 0.5, 0.2, 0.05)
    config["evaluation"]["metrics"] = st.multiselect(
        "Métricas a comparar", METRIC_NAMES, default=["roc_auc", "f1", "balanced_accuracy", "average_precision"],
        format_func=lambda value: LABELS[value])
    with st.expander("Identificación en MLflow"):
        left, right = st.columns(2)
        experiment = left.text_input("Experimento MLflow", "streamlit_comparacion")
        name = right.text_input("Nombre de la batería", "comparacion_interactiva")
    config["tracking"] = {"experiment_name": experiment, "run_name": name}
    for field in ("optimization", "threshold_optimization", "perturbation"):
        config.pop(field, None)

    st.subheader("Variantes para comparar")
    if "variant_ids" not in st.session_state:
        st.session_state["variant_ids"] = [0, 1]
        st.session_state["next_variant_id"] = 2
    if st.button("Añadir variante"):
        st.session_state["variant_ids"].append(st.session_state["next_variant_id"])
        st.session_state["next_variant_id"] += 1
    variants, errors = [], []
    for variant_id in list(st.session_state["variant_ids"]):
        title = st.session_state.get(f"variant_{variant_id}_name",
                                    {0: "LightGBM base", 1: "TabPFN base"}.get(variant_id, f"Variante {variant_id + 1}"))
        with st.expander(f"Variante · {title}", expanded=True):
            if st.button("Eliminar variante", key=f"remove_{variant_id}",
                         disabled=len(st.session_state["variant_ids"]) == 1):
                st.session_state["variant_ids"].remove(variant_id)
                st.rerun()
            try:
                variants.append(variant_editor(config, X, variant_id))
            except (ValueError, yaml.YAMLError) as error:
                errors.append(f"{title}: {error}")
                st.error(errors[-1])
    if errors:
        raise ValueError("Corrige las variantes indicadas.")
    names = [variant["name"] for variant in variants]
    if any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("Cada variante necesita un nombre no vacío y único.")
    battery = {
        "name": name, "datasets": [], "models": list(dict.fromkeys(v["model"] for v in variants)),
        "split_seeds": parse_numbers(seeds_text, seeds=True), "train_sizes": [1.0],
        "sampling_seed": 123, "model_seed": 42, "variants": variants,
        "tracking": {"experiment_name": experiment},
    }
    config = validate_config(config)
    for variant in variants:
        effective = variant_config(config, battery, variant, variant["model"])
        select_features(X, effective.get("features", {}))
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
        table, summary, plan = saved_results(run_id)
    except Exception as error:
        st.warning(f"Todavía no se pueden leer los artefactos de esta batería: {error}")
        return
    st.subheader(plan["battery"]["name"])
    st.caption(f"Resultados guardados · {', '.join(sorted(table['dataset'].unique()))} · Run {run_id}")
    columns = st.columns(4)
    columns[0].metric("Ejecuciones previstas", summary["total"])
    columns[1].metric("Completadas", summary["completed"])
    columns[2].metric("Fallidas", summary["failed"])
    columns[3].metric("Variantes", table["variant"].nunique())
    base_url = st.session_state.get("mlflow_ui", "http://localhost:5000").rstrip("/")
    if base_url.startswith(("http://", "https://")):
        st.link_button("Abrir batería en MLflow", f"{base_url}/#/experiments/{summary['experiment_id']}/runs/{run_id}")
    if summary["failed"]:
        st.warning("Los boxplots incluyen las ejecuciones completadas de cada variante. Los fallos pueden dejar distintas semillas y cantidades de repeticiones por grupo; consulta la tabla completa.")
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
    st.caption("Una caja por variante y un punto por ejecución. Si configuraste varios tamaños de entrenamiento, se agrupan en la misma caja.")
    completed = table.loc[table["status"].eq("completed")]
    # Leer las métricas de la ejecución guardada, no de los controles actuales.
    metrics = list(dict.fromkeys(
        metric for job in plan.get("jobs", [])
        for metric in job["config"]["evaluation"]["metrics"]
    ))
    if not metrics:
        metrics = [column.removeprefix("metric.") for column in table if column.startswith("metric.")]
    left, right = st.columns(2)
    for container, options, label, labels, key, prefix in (
        (left, metrics, "Métrica del boxplot",
         {metric: LABELS.get(metric, metric) for metric in metrics}, f"result_metric_{run_id}", "metric."),
        (right, [column for column in PLOT_TIMINGS if column in table], "Tiempo del boxplot",
         PLOT_TIMINGS, f"result_time_{run_id}", ""),
    ):
        with container:
            if not options:
                st.info("No hay datos guardados disponibles para este boxplot.")
                continue
            selected = st.selectbox(label, options, format_func=lambda value, names=labels: names[value], key=key)
            column = prefix + selected
            # Se genera desde results.csv, sin volver a ejecutar los modelos.
            data = cached_boxplot(table, column)
            if data:
                st.image(data, width="stretch")
                filename = column.replace(".", "_")
                st.download_button("Descargar boxplot PNG", data, f"{run_id}_{filename}.png",
                                   "image/png", key=f"download_{filename}")
            else:
                st.info("No hay ejecuciones completadas con datos para este boxplot.")
    st.caption("Entrenamiento: ajuste final (fit). Inferencia: predict + predict_proba sobre test. "
               "Duración total: también incluye preparación, inicialización, búsquedas de hiperparámetros y umbral, "
               "evaluación y parte del registro. TabPFN incluye red y servicio remoto.")
    with st.expander("Tablas y configuración"):
        st.markdown("**Resumen de ejecuciones completadas**")
        st.dataframe(aggregate_results(completed), hide_index=True, width="stretch")
        st.markdown("**Todas las ejecuciones**")
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Descargar resultados CSV", table.to_csv(index=False).encode("utf-8"),
                           f"{run_id}_results.csv", "text/csv")
        st.download_button("Descargar plan reproducible JSON", json.dumps(plan, ensure_ascii=False, indent=2),
                           f"{run_id}_plan.json", "application/json")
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
            count = count_runs(battery)
            st.info(f"{count} ejecuciones finales · {len(battery['variants'])} variantes · {estimate_fits(battery)} ajustes de modelo en total.")
            has_token = any(os.getenv(key, "").strip() for key in ("TABPFN_TOKEN", "TABPFN_API_KEY"))
            token = st.text_input("Token TabPFN (opcional si ya está en el entorno)", type="password", key="tabpfn_token")
            st.caption("El token introducido aquí prevalece sobre el del entorno. Pega únicamente el token, sin comillas ni el prefijo Bearer.")
            st.caption("TabPFN enviará los datos preprocesados a su servicio remoto. El token solo se transmite al proceso de ejecución; no se escribe en configuraciones ni en MLflow.")
            needs_token = "tabpfn" in battery["models"]
            if needs_token and not (has_token or token.strip()):
                st.info("Configura TABPFN_TOKEN / TABPFN_API_KEY o introduce un token para ejecutar las variantes TabPFN.")
            if st.button("Ejecutar comparación", type="primary", width="stretch",
                         disabled="active_job" in st.session_state or (needs_token and not (has_token or token.strip()))):
                launch(config, battery, upload_frame, metadata, token)
                st.rerun()
    except (ValueError, KeyError, OSError, yaml.YAMLError, pd.errors.ParserError) as error:
        st.error(f"Revisa la configuración: {error}")
    results_section()


if __name__ == "__main__":
    main()
