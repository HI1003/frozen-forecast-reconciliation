"""Test the generated forecast namespace directly."""

from pathlib import Path
from unittest import TestCase

from src.support.paths.forecasts import base_forecast_path


class BasePaths(TestCase):
    def test_forecast_paths_include_experiment_dataset_and_model(self):
        root = Path('checkout')
        for exp in ('main', 'reader-2'):
            with self.subTest(experiment=exp):
                self.assertEqual(
                    base_forecast_path(root, exp, 'walmart', 'chronos2'),
                    root/'runs'/'base_forecasts'/exp/'walmart'/'walmart_chronos2.npz',
                )

    def test_rejects_unsafe_path_components(self):
        for identity in (('..', 'walmart', 'chronos2'), ('exp', '../walmart', 'chronos2'),
                         ('exp', 'walmart', 'folder/chronos2')):
            with self.subTest(identity=identity), self.assertRaises(ValueError):
                base_forecast_path(Path('checkout'), *identity)
