"""Pruebas de interacción de Streamlit sin navegador ni llamadas remotas."""

import unittest
import os
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


class StreamlitTests(unittest.TestCase):
    def app(self):
        with patch("app.dashboard.list_batteries", return_value=[]):
            return AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30).run()

    def test_initial_sections_and_all_builtin_datasets(self):
        app = self.app()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 0)
        self.assertEqual([header.value for header in app.header],
                         ["1. Elección del dataset", "2. Configuración de la experimentación", "3. Resultados"])
        self.assertEqual(app.session_state["variant_ids"], [0, 1])
        self.assertEqual(app.selectbox(key="variant_0_model").value, "lightgbm")
        self.assertEqual(app.selectbox(key="variant_1_model").value, "tabpfn")
        self.assertEqual(app.text_input(key="variant_1_name").value, "TabPFN base")
        self.assertEqual(app.text_input(key="variant_0_sizes").value, "1.0")
        self.assertEqual(app.text_input(key="variant_1_sizes").value, "1.0")
        self.assertEqual(len([item for item in app.text_input if item.label == "Tamaños de entrenamiento"]), 2)
        for dataset in ("Telco Customer Churn", "Default of Credit Card Clients"):
            with patch("app.dashboard.list_batteries", return_value=[]):
                app.selectbox[0].select(dataset).run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.error), 0)

    def test_invalid_config_does_not_hide_existing_results_section(self):
        app = self.app()
        field = next(item for item in app.text_input if item.label == "Tamaños de entrenamiento")
        with patch("app.dashboard.list_batteries", return_value=[]):
            field.set_value("1").run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("train_sizes" in item.value for item in app.error))
        self.assertEqual(app.header[-1].value, "3. Resultados")

    def test_optional_tuning_and_noise_controls(self):
        app = self.app()
        for label in ("Optimizar hiperparámetros", "Optimizar umbral con probabilidades out-of-fold"):
            with patch("app.dashboard.list_batteries", return_value=[]):
                next(item for item in app.checkbox if item.label == label).check().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 0)
        self.assertTrue(any("51 ajustes" in info.value for info in app.info))
        with patch("app.dashboard.list_batteries", return_value=[]):
            next(item for item in app.checkbox if item.label == "Aplicar perturbaciones al entrenamiento").check().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("noise_columns" in error.value for error in app.error))

    def test_add_remove_and_independent_configuration(self):
        app = self.app()
        with patch("app.dashboard.list_batteries", return_value=[]), patch.dict(os.environ, {}, clear=True):
            app.number_input(key="variant_0_trees").set_value(77).run()
            next(button for button in app.button if button.label == "Añadir variante").click().run()
            self.assertEqual(app.session_state["variant_ids"], [0, 1, 2])
            self.assertEqual(app.text_input(key="variant_2_sizes").value, "1.0")
            app.text_input(key="variant_2_name").set_value("Otro LightGBM").run()
            app.text_input(key="variant_2_sizes").set_value("1.0").run()
            app.button(key="remove_1").click().run()
            self.assertEqual(app.session_state["variant_ids"], [0, 2])
            self.assertEqual(app.number_input(key="variant_0_trees").value, 77)
            self.assertEqual(app.text_input(key="variant_2_sizes").value, "1.0")
            self.assertEqual(app.text_input(key="variant_2_name").value, "Otro LightGBM")
            self.assertFalse(next(b for b in app.button if b.label == "Ejecutar comparación").disabled)
            self.assertTrue(any("6 ejecuciones finales" in item.value for item in app.info))
            app.text_input(key="variant_2_name").set_value("LightGBM base").run()
            self.assertTrue(any("único" in item.value for item in app.error))
            app.text_input(key="variant_2_name").set_value("Otro LightGBM").run()
            app.button(key="remove_0").click().run()
            self.assertTrue(app.button(key="remove_2").disabled)
            self.assertEqual(len(app.exception), 0)

    def test_results_use_saved_metrics_and_show_two_boxplots_without_pairs(self):
        app = self.app()
        rows = [{"dataset": "test", "variant": name, "model": "lightgbm", "status": "completed",
                 "split_seed": seed, "train_size_requested": 1.0, "n_train_selected": 60,
                 "metric.f1": 0.5 + seed / 100, "metric.accuracy": 0.8, "duration_seconds": seed / 10,
                 "training_seconds": seed / 20, "inference_seconds": seed / 100}
                for name in ("Base", "Ajustada") for seed in (10, 20)]
        rows.append({**rows[0], "variant": "Fallida", "status": "failed", "error": "failure"})
        plan = {"battery": {"name": "Guardada"}, "jobs": [
            {"config": {"evaluation": {"metrics": ["f1", "accuracy"]}}}]}
        summary = {"total": 5, "completed": 4, "failed": 1, "experiment_id": "1"}
        app.session_state["result_run_id"] = "boxplot_test"
        with patch("app.dashboard.list_batteries", return_value=[]), patch(
            "app.dashboard.read_battery", return_value=(pd.DataFrame(rows), summary, plan)
        ):
            app.run()
            selector = app.selectbox(key="result_metric_boxplot_test")
            self.assertEqual(selector.options, ["F1", "Exactitud"])
            self.assertEqual(len(app.get("image")), 2)
            selector.select("accuracy").run()
            self.assertEqual(app.selectbox(key="result_metric_boxplot_test").value, "accuracy")
            timing = app.selectbox(key="result_time_boxplot_test")
            self.assertEqual(timing.options, ["Duración total", "Entrenamiento", "Inferencia"])
            for value in ("training_seconds", "inference_seconds", "duration_seconds"):
                app.selectbox(key="result_time_boxplot_test").select(value).run()
                self.assertEqual(app.selectbox(key="result_time_boxplot_test").value, value)
                self.assertEqual(app.selectbox(key="result_metric_boxplot_test").value, "accuracy")
                self.assertEqual(len(app.get("image")), 2)
            self.assertEqual(len(app.get("image")), 2)
            self.assertEqual(len(app.exception), 0)


if __name__ == "__main__":
    unittest.main()
