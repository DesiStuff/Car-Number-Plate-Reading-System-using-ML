"""Checks that the data, regression results, scripts and notebooks still work.

Run from the repository root: python -m pytest tests
Car detection and OCR are not covered: they need the YOLOv3 weights and Tesseract.
"""
import ast
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
NOTEBOOK = ROOT / "notebooks" / "number_plate_recognition.ipynb"


def code_cells(path):
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    sources = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    # Drop notebook-only commands such as %matplotlib inline
    return [re.sub(r"^%.*$", "", s, flags=re.M) for s in sources]


def readme_rmse():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    return [float(re.search(rf"\| `{c}` \([a-z]+\) \| ([\d.]+) \|", text).group(1)) for c in ("a1", "b1", "a2", "b2")]


def test_annotations_are_complete():
    car = pd.read_csv(ROOT / "data/annotations/car_coord.csv")
    plate = pd.read_csv(ROOT / "data/annotations/train_annotations.csv")
    assert len(car) == len(plate) == 40
    assert list(car["filename"]) == list(plate["filename"])
    assert not car.isna().any().any() and not plate.isna().any().any()
    assert (car["x2"] > car["x1"]).all() and (car["y2"] > car["y1"]).all()
    assert (plate["a2"] > plate["a1"]).all() and (plate["b2"] > plate["b1"]).all()


@pytest.mark.parametrize("folder, count", [("train", 6), ("test", 6), ("samples", 3)])
def test_images_open(folder, count):
    files = [f for f in (ROOT / "data/images" / folder).iterdir() if f.suffix in {".png", ".jpg"}]
    assert len(files) == count
    for f in files:
        assert cv2.imread(str(f)) is not None, f"{f.name} does not open"


def test_opencv_can_load_yolov3():
    # Removed in OpenCV 5, which is why requirements.txt stays on version 4
    assert hasattr(cv2.dnn, "readNetFromDarknet")


def test_evaluation_script_matches_readme():
    import evaluate
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import train_test_split

    _, X, y = evaluate.load()
    train, test = train_test_split(np.arange(len(y)), test_size=0.2, random_state=0)
    pred = LinearRegression().fit(X[train], y[train]).predict(X[test])
    rmse = np.sqrt(((pred - y[test]) ** 2).mean(axis=0))
    assert rmse == pytest.approx(readme_rmse(), abs=0.0006)
    evaluate.main()


def test_notebook_regression_matches_readme(monkeypatch):
    monkeypatch.chdir(NOTEBOOK.parent)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    scope = {"display": lambda *args: None}
    for source in code_cells(NOTEBOOK):
        if "readNetFromDarknet" in source:
            continue  # needs the YOLOv3 weights
        exec(compile(source, NOTEBOOK.name, "exec"), scope)
        if "mean_absolute_error" in source:
            break  # the regression has been trained and scored
    pairs = [(scope["y_test" + n], scope["y_pred" + n]) for n in ("", "1", "2", "3")]
    rmse = [np.sqrt(((t - p) ** 2).mean()) for t, p in pairs]
    assert rmse == pytest.approx(readme_rmse(), abs=0.0006)


def test_code_has_no_syntax_errors():
    for script in (ROOT / "src").glob("*.py"):
        ast.parse(script.read_text(encoding="utf-8"), script.name)
    for notebook in (ROOT / "notebooks").glob("*.ipynb"):
        for source in code_cells(notebook):
            ast.parse(source, notebook.name)
