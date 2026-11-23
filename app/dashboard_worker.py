"""Proceso aislado para ejecutar una batería desde Streamlit."""

import argparse
import json
import traceback
from pathlib import Path

from mlflow import MlflowClient

from .batteries import run_battery
from .comparison import log_comparison
from .dashboard import TRACKING_URI
from .tracking import retry_permission_error


def write_progress(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
    retry_permission_error(temporary.replace, path)


def execute(config_path, *, tracking_uri=TRACKING_URI):
    config_path = Path(config_path)
    progress_path = config_path.parent / "progress.json"
    summary = {}

    def progress(current):
        summary.update(current)
        write_progress(progress_path, {"state": "running", **summary})

    write_progress(progress_path, {"state": "validating"})
    try:
        summary = run_battery(config_path, tracking_uri=tracking_uri, on_progress=progress)
        write_progress(progress_path, {"state": "reporting", **summary})
        warning = None
        try:
            client = MlflowClient(tracking_uri=tracking_uri)
            for filename in ("battery.yaml", "dataset.yaml", "dataset_metadata.json"):
                path = config_path.parent / filename
                if path.exists():
                    client.log_artifact(summary["run_id"], str(path), artifact_path="dashboard")
            log_comparison(summary["run_id"], tracking_uri)
        except Exception as error:
            traceback.print_exc()
            warning = f"La batería se ha guardado, pero el informe no se pudo completar: {error}"
        write_progress(progress_path, {"state": "finished", **summary, "warning": warning})
        return 1 if summary["failed"] else 0
    except Exception as error:
        traceback.print_exc()
        write_progress(progress_path, {"state": "error", **summary,
                                      "error": f"{type(error).__name__}: {error}"})
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--tracking-uri", default=TRACKING_URI)
    args = parser.parse_args()
    return execute(args.config, tracking_uri=args.tracking_uri)


if __name__ == "__main__":
    raise SystemExit(main())
