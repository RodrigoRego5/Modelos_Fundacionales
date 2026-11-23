"""Informes de comparación basados en los resultados persistidos de una batería."""

import io
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from mlflow import MlflowClient

from .dashboard import TRACKING_URI, read_battery

PALETTE = {"lightgbm": "#2563A6", "tabpfn": "#D97732"}
LABELS = {
    "roc_auc": "ROC AUC", "f1": "F1", "accuracy": "Exactitud", "recall": "Sensibilidad",
    "pr_auc": "PR AUC (trapezoidal)", "balanced_accuracy": "Exactitud balanceada",
    "precision": "Precisión", "average_precision": "Average precision",
}
TIMINGS = {
    "duration_seconds": "Duración total",
    "training_seconds": "Entrenamiento final",
    "inference_seconds": "Inferencia (predict + predict_proba)",
    "search_seconds": "Búsqueda de hiperparámetros",
    "threshold_search_seconds": "Búsqueda de umbral",
    "preprocessing_seconds": "Preprocesamiento final",
}


def paired_results(table):
    """Solo pares completos, sin duplicados, sobre la misma partición y variante."""
    completed = table.loc[table["status"].eq("completed")].copy()
    if completed.empty:
        return completed
    keys = ["dataset", "variant", "partition_id"]
    valid = completed.groupby(keys, dropna=False).filter(
        lambda group: len(group) == 2 and set(group["model"]) == set(PALETTE)
        and group["test_sha256"].nunique() == 1
    )
    return valid.sort_values(["variant", "n_train_selected", "split_seed", "model"])


def aggregate_results(paired):
    if paired.empty:
        return pd.DataFrame()
    values = [column for column in paired if column.startswith("metric.") or column in TIMINGS]
    summary = paired.groupby(
        ["dataset", "variant", "train_size_requested", "n_train_selected", "model"], dropna=False
    )[values].agg(["mean", "std", "count"])
    summary.columns = [f"{name}.{stat}" for name, stat in summary.columns]
    return summary.reset_index()


def paired_differences(paired):
    if paired.empty:
        return pd.DataFrame()
    metrics = [column for column in paired if column.startswith("metric.")]
    keys = ["dataset", "variant", "partition_id", "split_seed", "n_train_selected"]
    wide = paired.pivot(index=keys, columns="model", values=metrics)
    difference = pd.DataFrame(index=wide.index)
    for metric in metrics:
        difference[metric] = wide[(metric, "tabpfn")] - wide[(metric, "lightgbm")]
    return difference.reset_index()


def _condition_labels(frame):
    frame = frame.copy()
    labels = pd.Series("", index=frame.index)
    # La información común va al título, dejando espacio para los datos.
    if frame["dataset"].nunique() > 1:
        labels += frame["dataset"].astype(str) + "\n"
    if frame["variant"].nunique() > 1:
        labels += frame["variant"].astype(str).str.replace("__", " · ", regex=False) + "\n"
    frame["condition"] = labels + "n = " + frame["n_train_selected"].astype(int).astype(str)
    return frame


def _context_title(frame):
    common = [str(frame[column].iloc[0]).replace("__", " · ")
              for column in ("dataset", "variant") if frame[column].nunique() == 1]
    return "\n" + " / ".join(common) if common else ""


def _grid(count, title, conditions):
    columns = min(count, 2)
    rows = math.ceil(count / columns)
    figure = Figure(figsize=(13, rows * max(3.5, 0.38 * conditions + 1.5)), layout="constrained")
    axes = figure.subplots(rows, columns, squeeze=False).flatten()
    figure.suptitle(title, fontsize=15, fontweight="bold")
    for axis in axes[count:]:
        axis.set_visible(False)
    for axis in axes[:count]:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="x", color="#E2E8F0", linewidth=0.7)
        axis.set_axisbelow(True)
    return figure, axes


def comparison_figures(table):
    """PNG sin estado global de pyplot. Media ± DE entre semillas; no IC."""
    paired = paired_results(table)
    if paired.empty:
        return {}
    data = _condition_labels(paired)
    metrics = [column for column in data if column.startswith("metric.")]
    figures = {}
    for name, values, labels, title in (
        ("metrics", metrics, {f"metric.{k}": v for k, v in LABELS.items()},
         "Métricas en test · pares completos · media ± DE"),
        ("timings", [column for column in TIMINGS if column in data], TIMINGS,
         "Coste por ejecución · segundos · media ± DE"),
    ):
        if not values:
            continue
        figure, axes = _grid(len(values), title + _context_title(data), data["condition"].nunique())
        for index, (column, axis) in enumerate(zip(values, axes)):
            sns.pointplot(data=data, x=column, y="condition", hue="model", palette=PALETTE,
                          hue_order=list(PALETTE), errorbar="sd", dodge=0.35,
                          linestyles="none", markers=["o", "D"], ax=axis)
            axis.set(title=labels.get(column, column), ylabel="", xlabel="Segundos" if name == "timings" else "Puntuación")
            if name == "metrics":
                axis.set_xlim(-0.03, 1.03)
            else:
                axis.set_xlim(left=0)
            if index:
                axis.get_legend().remove()
            else:
                legend = axis.legend(title="Modelo", loc="best", frameon=False)
                for text in legend.get_texts():
                    text.set_text({"lightgbm": "LightGBM", "tabpfn": "TabPFN"}.get(text.get_text(), text.get_text()))
        figures[name] = figure
    if metrics:
        differences = _condition_labels(paired_differences(paired))
        figure, axes = _grid(len(metrics), "Diferencias pareadas · TabPFN − LightGBM · media ± DE" + _context_title(data),
                             differences["condition"].nunique())
        for column, axis in zip(metrics, axes):
            sns.pointplot(data=differences, x=column, y="condition", color=PALETTE["tabpfn"],
                          errorbar="sd", linestyles="none", ax=axis)
            axis.axvline(0, color="#475569", linestyle="--", linewidth=1)
            axis.set(title=LABELS.get(column.removeprefix("metric."), column),
                     xlabel="← Favorece LightGBM     |     Favorece TabPFN →", ylabel="")
        figures["paired_differences"] = figure
    images = {}
    for name, figure in figures.items():
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=150, facecolor="white", bbox_inches="tight")
        images[name] = buffer.getvalue()
        figure.clear()
    return images


def log_comparison(run_id, tracking_uri=TRACKING_URI):
    """Añade el informe al padre sin reabrirlo ni cambiar su estado final."""
    table, _, _ = read_battery(run_id, tracking_uri)
    paired = paired_results(table)
    images = comparison_figures(table)
    client = MlflowClient(tracking_uri=tracking_uri)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for name, data in images.items():
            (root / f"{name}.png").write_bytes(data)
        aggregate_results(paired).to_csv(root / "aggregate.csv", index=False)
        paired_differences(paired).to_csv(root / "paired_differences.csv", index=False)
        (root / "methodology.txt").write_text(
            "Solo pares LightGBM/TabPFN completados con la misma partición y variante.\n"
            f"Ejecuciones incluidas: {len(paired)} de {len(table)}; pares: {len(paired) // 2}.\n"
            "Los grupos mantienen separados dataset, variante y tamaño seleccionado.\n"
            "Barras: desviación estándar entre semillas, no intervalo de confianza.\n"
            "Una semilla no permite estimar dispersión (DE ausente).\n"
            "TabPFN remoto incluye latencia de red/servicio; LightGBM se ejecuta localmente.\n"
            "duration_seconds incluye carga, selección y optimización; no todo el coste de logging.\n",
            encoding="utf-8",
        )
        client.log_artifacts(run_id, directory, artifact_path="comparison")
    return images
