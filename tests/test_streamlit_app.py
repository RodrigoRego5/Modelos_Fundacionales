"""Pruebas de interacción de Streamlit sin navegador ni llamadas remotas."""

import unittest
from pathlib import Path
from unittest.mock import patch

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
        preprocessing = next(item for item in app.expander if item.label == "Preprocesamiento y variables")
        self.assertTrue(any(item.label == "Tamaños de entrenamiento" for item in preprocessing.text_input))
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
        self.assertEqual(len(app.error), 1)
        self.assertEqual(app.header[-1].value, "3. Resultados")

    def test_optional_tuning_and_noise_controls(self):
        app = self.app()
        for label in ("Optimizar hiperparámetros", "Optimizar umbral con probabilidades out-of-fold"):
            with patch("app.dashboard.list_batteries", return_value=[]):
                next(item for item in app.checkbox if item.label == label).check().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 0)
        self.assertTrue(any("288 ajustes" in info.value for info in app.info))
        with patch("app.dashboard.list_batteries", return_value=[]):
            next(item for item in app.checkbox if item.label == "Aplicar perturbaciones al entrenamiento").check().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("noise_columns" in error.value for error in app.error))


if __name__ == "__main__":
    unittest.main()
