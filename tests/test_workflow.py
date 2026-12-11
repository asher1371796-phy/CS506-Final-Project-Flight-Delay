"""Check important notebook rules using small synthetic datasets."""

import ast
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from run_project import read_code_cells

ROOT = Path(__file__).resolve().parents[1]


def execute_cell(notebook, anchor, namespace):
    """Run the actual notebook cell, located by a unique piece of code."""
    matches = [
        (number, source)
        for number, source in read_code_cells(ROOT / notebook)
        if anchor in source
    ]
    if len(matches) != 1:
        raise AssertionError(f"Expected one cell containing {anchor!r}.")
    number, source = matches[0]
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(source, f"{notebook}, cell {number}", "exec"), namespace)


def execute_assignment(notebook, name, namespace):
    """Run a notebook's actual split expression without fitting its models."""
    matches = []
    for _, source in read_code_cells(ROOT / notebook):
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == name
                for target in node.targets
            ):
                matches.append(node)
    if len(matches) != 1:
        raise AssertionError(f"Expected one assignment to {name!r}.")
    code = ast.Module(body=matches, type_ignores=[])
    exec(compile(code, notebook, "exec"), namespace)


class WorkflowTests(unittest.TestCase):
    def test_delay_and_cancellation_keep_the_right_flights(self):
        flights = pd.DataFrame({
            "Cancelled": [0, 0, 1, 0, 0, 2, np.nan],
            "Diverted": [0, 0, 0, 1, 0, 0, 0],
            "ArrDel15": [0, 1, np.nan, 1, 2, 0, 1],
        })
        namespace = {"flights": flights}
        execute_cell("Data_cleaning.ipynb", "delay_sample =", namespace)
        self.assertEqual(namespace["delay_sample"]["FlightRowID"].tolist(), [0, 1])
        self.assertEqual(
            namespace["cancel_sample"]["FlightRowID"].tolist(), [0, 1, 2, 3, 4]
        )

    def test_chronological_split_boundaries(self):
        table = pd.DataFrame({
            "FlightDate": pd.to_datetime([
                "2021-12-31", "2022-01-01", "2024-12-31", "2025-01-01",
                "2025-12-31", "2026-01-01", "2026-07-31", "2026-08-01",
            ])
        })
        table["Year"] = table["FlightDate"].dt.year
        namespace = {"table": table}
        expected = {
            "train": [1, 2],
            "validation": [3, 4],
            "final_train": [1, 2, 3, 4],
            "test": [5, 6],
        }
        for name, indices in expected.items():
            with self.subTest(split=name):
                execute_assignment("Modeling.ipynb", name, namespace)
                self.assertEqual(namespace[name].index.tolist(), indices)

    def test_actual_weather_uses_only_recent_past_observations(self):
        flights = pd.DataFrame({
            "FlightRowID": [10, 11, 12, 13, 14, 15],
            "Year": [2025, 2025, 2025, 2025, 2025, 2026],
            "DepartureUTC": pd.to_datetime([
                "2025-01-01T12:00Z", "2025-01-01T12:01Z",
                "2025-01-01T14:02Z", "2025-01-01T09:59Z", None,
                "2026-01-01T12:00Z",
            ], utc=True),
        })
        weather = pd.DataFrame({
            "valid": pd.to_datetime(
                ["2025-01-01T10:00Z", "2025-01-01T12:01Z"], utc=True
            ),
            "WeatherSourceRow": [1, 2],
            "tmpf": [40.0, 60.0], "relh": [50.0, 70.0],
            "sknt": [10.0, 20.0], "gust": [15.0, 25.0],
            "vsby": [10.0, 2.0], "skyc1": ["CLR", "OVC"],
            "LowVisibility": [0.0, 0.0],
        })
        namespace = {
            "pd": pd, "flights": flights, "weather": weather,
            "weather_time_limit": 120,
        }
        execute_cell("Data_cleaning.ipynb", "analysis_flights =", namespace)
        actual = namespace["actual_weather"].set_index("FlightRowID")
        self.assertEqual(actual.index.tolist(), [10, 11, 12, 13, 14])
        self.assertEqual(actual.loc[10, "ActualTemp"], 40.0)
        self.assertEqual(actual.loc[10, "WeatherAgeMinutes"], 120.0)
        self.assertEqual(actual.loc[11, "ActualTemp"], 60.0)
        self.assertTrue(actual.loc[[12, 13, 14], "ActualTemp"].isna().all())

    def test_historical_weather_rejects_evaluation_year_and_later(self):
        namespace = {"pd": pd, "np": np}
        execute_cell("Modeling.ipynb", "def historical_scores(", namespace)
        flights = pd.DataFrame({"Year": [2025]})
        for years in [[], [2025], [2026], [2024, 2025]]:
            with self.subTest(years=years), self.assertRaises(ValueError):
                namespace["historical_scores"](
                    None, flights, pd.DataFrame({"Year": years}),
                    None, None, None, [50],
                )

    def test_taf_respects_six_hour_cutoff_and_forecast_expiry(self):
        flights = pd.DataFrame({
            "FlightRowID": [1, 2, 3],
            "DepartureUTC": pd.to_datetime([
                "2025-01-01T12:00Z", "2025-01-01T11:59Z", "2025-01-01T18:00Z",
            ], utc=True),
        })
        available = pd.to_datetime(
            ["2025-01-01T06:00Z", "2025-01-01T06:01Z"], utc=True
        )
        periods = pd.DataFrame({
            "TAFAvailableUTC": available,
            "FromUTC": available,
            "UntilUTC": pd.to_datetime(["2025-01-01T18:00Z"] * 2, utc=True),
            "TAFWindKt_6h": [10.0, 30.0],
            "TAFVisBelow3_6h": [0.0, 1.0],
        })
        with tempfile.TemporaryDirectory() as folder:
            namespace = {
                "pd": pd, "flights": flights, "periods": periods,
                "issues": pd.DataFrame({"TAFAvailableUTC": available}),
                "save_folder": Path(folder),
            }
            execute_cell("Data_cleaning.ipynb", "# 10D.", namespace)
            forecast = namespace["forecast"].set_index("FlightRowID")
        self.assertEqual(forecast.index.tolist(), [1, 2, 3])
        self.assertEqual(forecast.loc[1, "TAFAvailableUTC_6h"], available[0])
        self.assertEqual(forecast.loc[1, "TAFWindKt_6h"], 10.0)
        self.assertTrue(pd.isna(forecast.loc[2, "TAFAvailableUTC_6h"]))
        self.assertEqual(forecast.loc[3, "TAFAvailableUTC_6h"], available[1])
        self.assertTrue(pd.isna(forecast.loc[3, "TAFWindKt_6h"]))


if __name__ == "__main__":
    unittest.main()
