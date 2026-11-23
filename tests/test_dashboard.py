"""Pruebas del adaptador, emparejado y flujo completo con MLflow aislado."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mlflow
import pandas as pd
from sklearn.linear_model import LogisticRegression

from app import tracking
from app.batteries import _log_results, build_plan
from app.comparison import aggregate_results, comparison_figures, paired_differences, paired_results
from app.dashboard import (estimate_fits, make_variants, parse_numbers, persist_upload,
                           read_battery, read_progress, read_upload, save_request, tabpfn_auth_failed)
from app.dashboard_worker import execute, write_progress
from app.models import build_tabpfn


class DashboardTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.frame = pd.DataFrame({"value": range(80), "category": ["a", "b"] * 40,
                                   "target": ["no", "yes"] * 40})
        self.path = persist_upload(self.frame, "target", "yes", root=self.root)
        self.config = {
            "name": "uploaded", "dataset": {"path": self.path.as_posix(), "target": "target"},
            "preprocessing": {"numerical_missing": "median", "categorical_encoding": "one_hot"},
            "split": {"test_size": 0.2, "random_state": 42},
            "evaluation": {"metrics": ["roc_auc", "f1"]},
            "models": {"lightgbm": {"n_estimators": 2, "n_jobs": 1, "min_child_samples": 2}, "tabpfn": {}},
            "tracking": {"experiment_name": "dashboard_tests", "run_name": "uploaded"},
        }
        self.battery = {
            "name": "comparison", "datasets": [], "models": ["lightgbm", "tabpfn"],
            "split_seeds": [10, 20], "train_sizes": [20, 1.0], "sampling_seed": 123, "model_seed": 42,
            "variants": make_variants(["median"], ["one_hot"]),
            "tracking": {"experiment_name": "dashboard_tests"},
        }

    def test_progress_replace_recovers_from_a_temporary_windows_lock(self):
        path = self.root / "progress.json"
        path.write_text('{"state": "running"}', encoding="utf-8")
        replace = Path.replace
        attempts = []

        def locked_once(source, target):
            attempts.append(target)
            if len(attempts) == 1:
                self.assertEqual(read_progress(target)["state"], "running")
                raise PermissionError("file is open in another process")
            return replace(source, target)

        with patch.object(Path, "replace", autospec=True, side_effect=locked_once), patch("app.tracking.sleep"):
            write_progress(path, {"state": "finished"})
        self.assertEqual(len(attempts), 2)
        self.assertEqual(read_progress(path), {"state": "finished"})
        self.assertFalse(path.with_suffix(".tmp").exists())

    def test_permanent_locks_and_non_permission_errors_are_not_hidden(self):
        operation = Mock(side_effect=PermissionError("denied"))
        with patch("app.tracking.sleep"), self.assertRaises(PermissionError):
            tracking.retry_permission_error(operation)
        self.assertEqual(operation.call_count, 8)
        operation = Mock(side_effect=RuntimeError("HTTP 401"))
        with self.assertRaises(RuntimeError):
            tracking.retry_permission_error(operation)
        self.assertEqual(operation.call_count, 1)

    def test_progress_read_preserves_last_state_during_lock(self):
        previous = {"state": "running", "completed": 2}
        with patch.object(Path, "read_text", side_effect=PermissionError("locked")):
            self.assertEqual(read_progress(self.root / "progress.json", previous), previous)
        self.assertEqual(read_progress(self.root / "missing.json"), {"state": "validating"})

    def test_battery_artifact_updates_retry_without_rerunning_models(self):
        path = save_request(self.config, self.battery, root=self.root)
        plan = build_plan(path)
        parent = SimpleNamespace(info=SimpleNamespace(run_id="test", experiment_id="1"))
        with patch("app.batteries.mlflow.log_text", side_effect=[PermissionError("locked"), None]) as log_text, \
             patch("app.batteries.mlflow.log_dict", side_effect=[PermissionError("locked"), None]) as log_dict, \
             patch("app.batteries.run_pipeline") as train, patch("app.tracking.sleep"):
            summary = _log_results(plan, {}, parent)
        self.assertEqual(summary["pending"], len(plan["jobs"]))
        self.assertEqual(log_text.call_count, 2)
        self.assertEqual(log_dict.call_count, 2)
        train.assert_not_called()

    def test_tabpfn_401_diagnostic_does_not_mislabel_other_failures(self):
        table = pd.DataFrame([
            {"model": "tabpfn", "status": "failed", "error": "RuntimeError: [HTTP 401] Invalid token"},
            {"model": "lightgbm", "status": "completed", "error": None},
        ])
        self.assertTrue(tabpfn_auth_failed(table))
        table.loc[0, "error"] = "RuntimeError: [HTTP 429] quota exceeded"
        self.assertFalse(tabpfn_auth_failed(table))
        self.assertFalse(tabpfn_auth_failed(table.drop(columns="error")))

    def test_tabpfn_token_whitespace_and_precedence_without_network(self):
        client = SimpleNamespace(set_access_token=Mock(), TabPFNClassifier=Mock())
        with patch.dict(sys.modules, {"tabpfn_client": client}), patch.dict(
            os.environ, {"TABPFN_TOKEN": "  environment-token  ", "TABPFN_API_KEY": "alias-token"}, clear=True
        ):
            build_tabpfn({}, apikey="  explicit-token\n")
            client.set_access_token.assert_called_with("explicit-token")
            build_tabpfn({})
            client.set_access_token.assert_called_with("environment-token")
            os.environ["TABPFN_TOKEN"] = "  "
            build_tabpfn({})
            client.set_access_token.assert_called_with("alias-token")

    def test_upload_mapping_and_stable_content_path(self):
        self.assertEqual(self.path, persist_upload(self.frame, "target", "yes", root=self.root))
        stored = pd.read_csv(self.path)
        self.assertEqual(stored["target"].tolist(), [0, 1] * 40)
        reversed_path = persist_upload(self.frame, "target", "no", root=self.root)
        self.assertNotEqual(self.path, reversed_path)
        self.assertEqual(self.frame["target"].iloc[0], "no")
        frame = self.frame.copy()
        frame.loc[0, "target"] = None
        path = persist_upload(frame, "target", "yes", root=self.root)
        self.assertTrue(pd.isna(pd.read_csv(path).loc[0, "target"]))
        with self.assertRaises(ValueError):
            persist_upload(self.frame, "value", 1, root=self.root)

    def test_upload_reading_separators_and_headers(self):
        frame = read_upload(b"ignored\nvalue;target\n1;yes\n2;no\n", "input.csv", ";", 1)
        self.assertEqual(list(frame), ["value", "target"])
        self.assertEqual(frame.shape, (2, 2))
        with self.assertRaises(ValueError):
            read_upload(b"value, value \n1,2\n", "input.csv")
        with self.assertRaisesRegex(ValueError, "No se pudo leer"):
            read_upload(b"not an Excel workbook", "broken.xlsx")

    def test_size_parser_preserves_int_float_semantics(self):
        values = parse_numbers("200, 0.5, 1.0")
        self.assertEqual([type(value) for value in values], [int, float, float])
        for value in ("", "1", "200,", "nan", "0.0", "-3", "1.0, 1.0"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_numbers(value)
        for value in ("1.0", "-1", str(2**32), "42, 42"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_numbers(value, seeds=True)

    def test_variants_and_fit_estimate_include_both_optimizations(self):
        optimization = {"n_iter": 4, "cv_folds": 2, "random_state": 1, "scoring": "f1",
                        "param_distributions": {"lightgbm": {"num_leaves": [3, 7]},
                                                "tabpfn": {"softmax_temperature": [0.9]}}}
        threshold = {"scoring": "f1", "cv_folds": 3, "random_state": 2}
        self.battery["variants"] = make_variants(
            ["median", "mean"], ["one_hot", "ordinal"], perturbation={"missing_fraction": 0.1},
            clean_reference=True, optimization=optimization, threshold=threshold)
        self.assertEqual(len(self.battery["variants"]), 8)
        # Por partición y variante: (1+3+2*2) + (1+3+1*2) = 14.
        self.assertEqual(estimate_fits(self.battery), 8 * 4 * 14)
        self.assertEqual(self.battery["variants"][0]["perturbation"], {})
        path = save_request(self.config, self.battery, root=self.root)
        plan = build_plan(path)
        self.assertEqual(len(plan["jobs"]), 64)
        self.assertEqual(len(plan["partitions"]), 4)
        self.assertTrue(all(job["config"]["threshold_optimization"] == threshold for job in plan["jobs"]))

    def test_invalid_size_fails_before_mlflow_or_training(self):
        self.battery["train_sizes"] = [65]
        path = save_request(self.config, self.battery, root=self.root)
        with self.assertRaises(ValueError):
            build_plan(path)

    def test_worker_cli_runs_in_a_separate_process(self):
        self.battery.update(models=["lightgbm"], split_seeds=[10], train_sizes=[20])
        path = save_request(self.config, self.battery, root=self.root)
        uri = "sqlite:///" + (self.root / "subprocess.db").as_posix()
        client = mlflow.MlflowClient(tracking_uri=uri)
        client.create_experiment("dashboard_tests", artifact_location=(self.root / "artifacts").as_uri())
        try:
            result = subprocess.run(
                [sys.executable, "-m", "app.dashboard_worker", "--config", str(path), "--tracking-uri", uri],
                cwd=Path(__file__).resolve().parents[1], capture_output=True, timeout=90,
            )
            self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
            progress = json.loads((path.parent / "progress.json").read_text(encoding="utf-8"))
            self.assertEqual((progress["state"], progress["completed"]), ("finished", 1))
            self.assertIsNone(progress["warning"])
        finally:
            client._tracking_client.store.engine.dispose()

    def test_reporting_excludes_unpaired_failures_and_preserves_sizes(self):
        rows = []
        for index, size in enumerate([20, 40]):
            for model, metric in [("lightgbm", 0.6), ("tabpfn", 0.8)]:
                rows.append({"dataset": "test", "variant": "clean", "partition_id": str(index),
                             "test_sha256": "same", "split_seed": 42, "n_train_selected": size,
                             "train_size_requested": size, "model": model, "status": "completed",
                             "metric.f1": metric, "training_seconds": 0.1})
        rows.append({**rows[0], "partition_id": "unpaired", "metric.f1": 0.01})
        rows.append({**rows[1], "partition_id": "unpaired", "status": "failed"})
        frame = pd.DataFrame(rows)
        paired = paired_results(frame)
        self.assertEqual(len(paired), 4)
        self.assertEqual(len(aggregate_results(paired)), 4)
        self.assertTrue((paired_differences(paired)["metric.f1"].round(3) == 0.2).all())
        images = comparison_figures(frame)
        self.assertEqual(set(images), {"metrics", "timings", "paired_differences"})
        self.assertTrue(all(image.startswith(b"\x89PNG") for image in images.values()))
        frame["status"] = "failed"
        self.assertEqual(comparison_figures(frame), {})

    def test_real_battery_worker_mlflow_reports_and_remote_failure(self):
        # LightGBM y MLflow reales. Solo el servicio remoto se sustituye localmente.
        self.battery["split_seeds"] = [10]
        self.battery["train_sizes"] = [40]
        search = {"n_iter": 1, "cv_folds": 2, "random_state": 3, "scoring": "f1",
                  "param_distributions": {"lightgbm": {"num_leaves": [3]},
                                          "tabpfn": {"softmax_temperature": [0.9]}}}
        self.battery["variants"] = make_variants(
            ["median"], ["one_hot"], optimization=search,
            threshold={"scoring": "f1", "cv_folds": 2, "random_state": 4})
        path = save_request(self.config, self.battery, root=self.root)
        uri = "sqlite:///" + (self.root / "tracking.db").as_posix()
        previous = mlflow.get_tracking_uri()
        try:
            with patch.object(tracking, "PROJECT_ROOT", self.root), patch(
                "app.models.build_tabpfn", side_effect=lambda params: LogisticRegression(random_state=42)
            ):
                self.assertEqual(execute(path, tracking_uri=uri), 0)
            progress = json.loads((path.parent / "progress.json").read_text(encoding="utf-8"))
            self.assertEqual((progress["state"], progress["completed"]), ("finished", 2))
            self.assertIsNone(progress["warning"])
            frame, summary, _ = read_battery(progress["run_id"], uri)
            self.assertEqual(len(paired_results(frame)), 2)
            self.assertEqual(frame["partition_id"].nunique(), 1)
            self.assertEqual(frame["training_data_sha256"].nunique(), 1)
            self.assertTrue(frame["decision_threshold"].notna().all())
            client = mlflow.MlflowClient(tracking_uri=uri)
            artifacts = {item.path for item in client.list_artifacts(progress["run_id"], "comparison")}
            self.assertIn("comparison/metrics.png", artifacts)
            children = client.search_runs([summary["experiment_id"]],
                                         filter_string=f"tags.mlflow.parentRunId = '{progress['run_id']}'")
            self.assertEqual(len(children), 2)
            # Fallo remoto: queda el resultado LightGBM, pero nunca un par falso.
            with patch.object(tracking, "PROJECT_ROOT", self.root), patch(
                "app.models.build_tabpfn", side_effect=RuntimeError("remote unavailable")
            ):
                self.assertEqual(execute(path, tracking_uri=uri), 1)
            failure = json.loads((path.parent / "progress.json").read_text(encoding="utf-8"))
            self.assertEqual(failure["failed"], 1)
            frame, _, _ = read_battery(failure["run_id"], uri)
            self.assertTrue(paired_results(frame).empty)
            self.assertEqual(client.get_run(failure["run_id"]).info.status, "FAILED")
        finally:
            mlflow.set_tracking_uri(previous)
            mlflow.MlflowClient(tracking_uri=uri)._tracking_client.store.engine.dispose()


if __name__ == "__main__":
    unittest.main()
