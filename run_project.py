"""Run the existing notebooks without exporting intermediate model results."""

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys

# Save plots without opening desktop windows during command-line runs.
os.environ.setdefault("MPLBACKEND", "Agg")

PROJECT_FOLDER = Path(__file__).resolve().parent


def read_code_cells(path):
    """Read code cells in their original notebook order."""
    notebook = json.loads(Path(path).read_text(encoding="utf-8"))
    for number, cell in enumerate(notebook["cells"], start=1):
        if cell["cell_type"] == "code":
            source = cell["source"]
            if isinstance(source, list):
                source = "".join(source)
            yield number, source


def run_notebook(path):
    """Execute Python cells in one namespace and return their variables."""
    from IPython.display import display

    path = Path(path)
    namespace = {"__name__": "__main__", "display": display}
    for number, source in read_code_cells(path):
        print(f"Running {path.name}: cell {number}", flush=True)
        exec(compile(source, f"{path.name}, cell {number}", "exec"), namespace)
    return namespace


def run_modeling():
    results = run_notebook(PROJECT_FOLDER / "Modeling.ipynb")

    # The notebook may already include the figure-generation cell.
    if not results.get("figure_paths"):
        from generate_model_figures import generate_model_figures

        results["figure_paths"] = generate_model_figures(
            results["validation_results"],
            results["validation_thresholds"],
            results["selected"],
            results["test_results"],
            results["test_predictions"],
            output_dir=PROJECT_FOLDER / "figures",
        )


def main():
    parser = argparse.ArgumentParser(
        description="Run downloading, cleaning, modeling, model figures, and EDA."
    )
    parser.add_argument(
        "--stage",
        choices=["all", "download", "clean", "model", "eda"],
        default="all",
        help="Run one stage, or the complete workflow (default: all).",
    )
    args = parser.parse_args()

    # All notebooks use paths relative to the repository root.
    previous_folder = Path.cwd()
    try:
        os.chdir(PROJECT_FOLDER)
        if args.stage in ["all", "download"]:
            subprocess.run(
                [sys.executable, str(PROJECT_FOLDER / "Raw_data_download.py")],
                check=True,
            )
        if args.stage in ["all", "clean"]:
            run_notebook(PROJECT_FOLDER / "Data_cleaning.ipynb")
            gc.collect()
        if args.stage in ["all", "model"]:
            run_modeling()
            gc.collect()
        if args.stage in ["all", "eda"]:
            run_notebook(PROJECT_FOLDER / "Data_visiualization.ipynb")
    finally:
        os.chdir(previous_folder)


if __name__ == "__main__":
    main()
