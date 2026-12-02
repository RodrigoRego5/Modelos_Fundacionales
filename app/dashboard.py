"""Adaptación de la interfaz al formato YAML y al almacenamiento existentes.

No entrena modelos: toda ejecución se delega en app.batteries.run_battery.
"""

import hashlib
import io
import json
from copy import deepcopy
from itertools import product
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import pandas as pd
import yaml
from mlflow import MlflowClient

from .config import validate_config
from .batteries import variant_models
from .datasets import PROJECT_ROOT
from .partitions import validate_train_size

TRACKING_URI = "sqlite:///" + (PROJECT_ROOT / "mlflow.db").as_posix()
DATASETS = {
    "Framingham": "configs/framingham.yaml",
    "Telco Customer Churn": "configs/telco.yaml",
    "Default of Credit Card Clients": "configs/credit.yaml",
}
WORK_DIR = PROJECT_ROOT / "results" / "streamlit"


def read_progress(path, fallback=None):
    """Mantiene el último estado durante un bloqueo de lectura transitorio."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, PermissionError, json.JSONDecodeError):
        return fallback if fallback is not None else {"state": "validating"}


def tabpfn_auth_failed(table):
    if "error" not in table:
        return False
    failures = table.loc[table["status"].eq("failed") & table["model"].eq("tabpfn"), "error"]
    return bool(failures.fillna("").str.contains(r"\b401\b|invalid token", case=False, regex=True).any())


def parse_numbers(text, *, seeds=False):
    """Conserva la distinción entre 200 filas y una fracción como 1.0."""
    tokens = text.split(",")
    if not tokens or any(not token.strip() for token in tokens):
        raise ValueError("Introduce una lista no vacía separada por comas.")
    try:
        values = [int(t.strip()) if seeds or not any(c in t.lower() for c in ".e")
                  else float(t.strip()) for t in tokens]
    except ValueError as error:
        raise ValueError("Usa números separados por comas y punto decimal (ej.: 200, 0.5, 1.0).") from error
    for value in values:
        if seeds:
            if not 0 <= value < 2**32:
                raise ValueError("Las semillas deben estar entre 0 y 2**32 - 1.")
        else:
            validate_train_size(value)
    if len(values) != len(set(values)):
        raise ValueError("No repitas semillas ni tamaños.")
    return values


def parse_mapping(text, label):
    value = yaml.safe_load(text)
    if not isinstance(value, dict):
        raise ValueError(f"{label} debe ser un mapa YAML.")
    return value


def read_upload(content, filename, separator=",", header=0):
    suffix = Path(filename).suffix.lower()
    if suffix not in {".csv", ".xls", ".xlsx"}:
        raise ValueError("Usa CSV, XLS o XLSX.")
    source = io.BytesIO(content)
    try:
        if suffix == ".csv":
            frame = pd.read_csv(source, sep=separator, header=header)
        else:
            frame = pd.read_excel(source, header=header)
    except Exception as error:
        raise ValueError(f"No se pudo leer el archivo: revisa formato, cabecera y separador. {error}") from error
    frame.columns = frame.columns.astype(str).str.strip()
    if not frame.columns.is_unique or any(not column for column in frame.columns):
        raise ValueError("Los nombres de columna deben ser únicos y no vacíos.")
    if frame.empty or len(frame.columns) < 2:
        raise ValueError("Se necesitan filas, una variable objetivo y al menos un predictor.")
    return frame


def persist_upload(frame, target, positive, *, root=WORK_DIR):
    """CSV canónico con objetivo 0/1; nombre por contenido, sin usar rutas del usuario."""
    labels = frame[target].dropna().unique().tolist()
    if len(labels) != 2 or positive not in labels:
        raise ValueError("Selecciona una clase positiva de un objetivo con exactamente dos clases.")
    result = frame.copy()
    result[target] = result[target].map({label: int(label == positive) for label in labels})
    content = result.to_csv(index=False, lineterminator="\n").encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()
    directory = Path(root) / "uploads"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{digest}.csv"
    if not path.exists():
        # Cada escritor utiliza su propio temporal incluso con dos sesiones iguales.
        temporary = directory / f"{uuid4().hex}.tmp"
        temporary.write_bytes(content)
        temporary.replace(path)
    return path


def make_variants(imputations, encodings, *, perturbation=None, clean_reference=False,
                  optimization=None, threshold=None):
    if not imputations or not encodings:
        raise ValueError("Selecciona al menos una imputación y una codificación.")
    conditions = [("configurada", perturbation or {})]
    if perturbation and clean_reference:
        conditions.insert(0, ("limpia", {}))
    return [
        {"name": f"{imputation}__{encoding}__{name}",
         "preprocessing": {"numerical_missing": imputation, "categorical_encoding": encoding},
         "perturbation": condition, "optimization": optimization,
         "threshold_optimization": threshold}
        for imputation, encoding, (name, condition) in product(imputations, encodings, conditions)
    ]


def estimate_fits(battery):
    """Número de ajustes, incluyendo candidatos/folds y el ajuste final."""
    total = 0
    for variant in battery["variants"]:
        search = variant.get("optimization")
        threshold = variant.get("threshold_optimization")
        for model in variant_models(battery, variant):
            fits = 1 + (threshold["cv_folds"] if threshold else 0)
            if search:
                space = search["param_distributions"][model]
                fits += min(search["n_iter"], prod(len(v) for v in space.values())) * search["cv_folds"]
            total += fits * len(variant.get("train_sizes", battery["train_sizes"]))
    return total * len(battery["split_seeds"])


def count_runs(battery):
    return len(battery["split_seeds"]) * sum(
        len(variant_models(battery, variant)) * len(variant.get("train_sizes", battery["train_sizes"]))
        for variant in battery["variants"])


def save_request(config, battery, *, root=WORK_DIR, metadata=None):
    """Guarda YAML reproducibles compatibles con la CLI; no cambia los originales."""
    config = validate_config(config)
    directory = Path(root) / uuid4().hex
    directory.mkdir(parents=True)
    dataset_path = directory / "dataset.yaml"
    dataset_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    battery = deepcopy(battery)
    battery["datasets"] = [dataset_path.as_posix()]
    path = directory / "battery.yaml"
    path.write_text(yaml.safe_dump(battery, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (directory / "dataset_metadata.json").write_text(
        json.dumps(metadata or {}, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def read_battery(run_id, tracking_uri=TRACKING_URI):
    """Los resultados de la interfaz proceden siempre de artefactos de MLflow."""
    client = MlflowClient(tracking_uri=tracking_uri)
    with TemporaryDirectory() as directory:
        def artifact(name):
            return Path(client.download_artifacts(run_id, name, directory))
        table = pd.read_csv(artifact("results.csv"))
        summary = json.loads(artifact("summary.json").read_text(encoding="utf-8"))
        plan = json.loads(artifact("plan.json").read_text(encoding="utf-8"))
    return table, summary, plan


def list_batteries(tracking_uri=TRACKING_URI):
    client = MlflowClient(tracking_uri=tracking_uri)
    experiments = client.search_experiments(max_results=1000)
    if not experiments:
        return []
    return client.search_runs(
        [experiment.experiment_id for experiment in experiments],
        filter_string="tags.run_kind = 'battery'", order_by=["attributes.start_time DESC"],
        max_results=100,
    )
