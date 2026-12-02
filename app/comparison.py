"""Informes de comparación basados en los resultados persistidos de una batería."""

import io
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import numpy as np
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
PLOT_TIMINGS = {
    "duration_seconds": "Duración total",
    "training_seconds": "Entrenamiento",
    "inference_seconds": "Inferencia",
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


def variant_boxplot(table, column):
    """Una caja por variante y un punto por ejecución, con estilo común para ambas UIs."""
    if column not in table:
        return None
    data = table.loc[table["status"].eq("completed") & table[column].notna()].copy()
    if data.empty:
        return None
    variants = table["variant"].drop_duplicates().tolist()
    order = [name for name in variants if name in set(data["variant"])]
    # El color de una variante no cambia al seleccionar otra métrica con datos ausentes.
    colors = dict(zip(variants, sns.color_palette("tab10" if len(variants) <= 10 else "husl", len(variants))))
    background, foreground, grid = "#0e1117", "#e6edf3", "#303942"
    figure = Figure(figsize=(max(6.4, 1.5 * len(order)), 4.6), layout="constrained",
                    facecolor=background)
    axis = figure.subplots()
    axis.set_facecolor(background)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=grid, linewidth=0.8)
    rng = np.random.default_rng(0)
    for position, name in enumerate(order):
        values = data.loc[data["variant"].eq(name), column].to_numpy()
        color = colors[name]
        axis.boxplot(values, positions=[position], widths=0.46, whis=1.5,
                     patch_artist=True, showfliers=False, manage_ticks=False,
                     boxprops={"facecolor": color, "edgecolor": color, "alpha": 0.9},
                     whiskerprops={"color": color, "linewidth": 1.3},
                     capprops={"color": color, "linewidth": 1.3},
                     medianprops={"color": background, "linewidth": 1.5})
        axis.scatter(position - 0.34 + rng.uniform(-0.035, 0.035, len(values)), values,
                     s=20, color=color, alpha=0.85, edgecolors="none", zorder=3)
    axis.set_xticks(range(len(order)), order)
    axis.set_xlim(-0.65, len(order) - 0.5)
    if len(order) > 4 or any(len(str(name)) > 22 for name in order):
        axis.tick_params(axis="x", labelrotation=25)
        for label in axis.get_xticklabels():
            label.set_horizontalalignment("right")
    is_metric = column.startswith("metric.")
    ylabel = (LABELS.get(column.removeprefix("metric."), column) if is_metric
              else f"{PLOT_TIMINGS.get(column, TIMINGS.get(column, column))} (s)")
    axis.set_xlabel("Variante", color=foreground, labelpad=14)
    axis.set_ylabel(ylabel, color=foreground, labelpad=10)
    axis.tick_params(colors=foreground, length=0, pad=8)
    axis.set_ylim(bottom=0, top=max(float(data[column].max()) * 1.12, 0.05))
    axis.spines[["top", "right"]].set_visible(False)
    for side in ("bottom", "left"):
        axis.spines[side].set_color(grid)
    return figure


def boxplot_png(table, column):
    figure = variant_boxplot(table, column)
    if figure is None:
        return None
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=150, facecolor=figure.get_facecolor(), bbox_inches="tight")
    figure.clear()
    return buffer.getvalue()


def comparison_figures(table):
    """Boxplots de métricas y tiempos seleccionables, incluidos éxitos sin pareja."""
    columns = {f"metric_{column.removeprefix('metric.')}": column
               for column in table if column.startswith("metric.")}
    columns["timings"] = "duration_seconds"
    columns["training_seconds"] = "training_seconds"
    columns["inference_seconds"] = "inference_seconds"
    images = {}
    for name, column in columns.items():
        image = boxplot_png(table, column)
        if image is not None:
            images[name] = image
    return images


def log_comparison(run_id, tracking_uri=TRACKING_URI):
    """Añade el informe al padre sin reabrirlo ni cambiar su estado final."""
    table, _, _ = read_battery(run_id, tracking_uri)
    completed = table.loc[table["status"].eq("completed")]
    images = comparison_figures(table)
    client = MlflowClient(tracking_uri=tracking_uri)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for name, data in images.items():
            (root / f"{name}.png").write_bytes(data)
        aggregate_results(completed).to_csv(root / "aggregate.csv", index=False)
        # Compatibilidad: diferencias solo si existen pares del formato anterior.
        paired_differences(paired_results(table)).to_csv(root / "paired_differences.csv", index=False)
        (root / "methodology.txt").write_text(
            f"Boxplots de ejecuciones completadas: {len(completed)} de {len(table)}.\n"
            "No se exige una pareja de otro modelo. Los fallos se conservan en results.csv.\n"
            "Una caja por variante, etiquetada únicamente con su nombre.\n"
            "Se agrupan todas sus ejecuciones completadas, incluidos distintos tamaños y datasets si los hay.\n"
            "Caja: Q1, mediana y Q3; bigotes: 1.5 IQR; puntos: todas las ejecuciones.\n"
            "Una sola repetición no permite estimar dispersión. No son intervalos de confianza.\n"
            "Con fallos, los grupos pueden contener distintas semillas y cantidades de repeticiones.\n"
            "TabPFN remoto incluye red/servicio; LightGBM se ejecuta localmente.\n"
            "duration_seconds incluye carga, selección y optimización; no todo el coste de logging.\n",
            encoding="utf-8",
        )
        client.log_artifacts(run_id, directory, artifact_path="comparison")
    return images
