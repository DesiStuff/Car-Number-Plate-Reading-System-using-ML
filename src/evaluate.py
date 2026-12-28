"""Compare the linear regression models with a simple baseline.

The baseline always predicts the average plate position from the training
images. Both are scored with leave-one-out cross-validation: each image is
predicted by models trained on all the others. Images that share an identical
car box are held out together, so a test image never has a twin in training.

Run from anywhere: python src/evaluate.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict, train_test_split

ANNOTATIONS = Path(__file__).resolve().parent.parent / "data" / "annotations"
COORDS = ["a1", "b1", "a2", "b2"]


def load():
    """Return car boxes, model inputs X and targets y, as in the notebook."""
    car = pd.read_csv(ANNOTATIONS / "car_coord.csv")
    plate = pd.read_csv(ANNOTATIONS / "train_annotations.csv")
    assert (car["filename"] == plate["filename"]).all()
    box = car[["x1", "y1", "x2", "y2"]].to_numpy(float)
    X = box / [800, 600, 800, 600]
    origin = box[:, [0, 1, 0, 1]]
    size = (box[:, 2:] - box[:, :2])[:, [0, 1, 0, 1]]
    y = (plate[COORDS].to_numpy(float) - origin) / size
    return box, X, y


def iou(p, t):
    """Overlap between predicted and true plate boxes (1 = perfect)."""
    wh = np.clip(np.minimum(p[:, 2:], t[:, 2:]) - np.maximum(p[:, :2], t[:, :2]), 0, None)
    inter = wh.prod(axis=1)
    area = lambda b: np.clip(b[:, 2:] - b[:, :2], 0, None).prod(axis=1)
    return inter / (area(p) + area(t) - inter)


def report(name, pred, y, box):
    err = pred - y
    rmse = np.sqrt((err ** 2).mean(axis=0))
    mae = np.abs(err).mean(axis=0)
    size = (box[:, 2:] - box[:, :2])[:, [0, 1, 0, 1]]
    overlap = iou(pred * size, y * size)
    print(f"\n{name}")
    print("  RMSE      ", "  ".join(f"{c}={v:.3f}" for c, v in zip(COORDS, rmse)), f" mean={rmse.mean():.3f}")
    print("  MAE       ", "  ".join(f"{c}={v:.3f}" for c, v in zip(COORDS, mae)), f" mean={mae.mean():.3f}")
    print(f"  Overlap    mean IoU={overlap.mean():.2f}, plates with IoU >= 0.5: {(overlap >= 0.5).sum()}/{len(y)}")


def main():
    box, X, y = load()
    groups = np.unique(box, axis=0, return_inverse=True)[1].ravel()
    print(f"{len(y)} images, {groups.max() + 1} distinct car boxes")

    models = {"Linear regression": LinearRegression(), "Baseline (average position)": DummyRegressor()}

    print("\n=== Original split: 32 train, 8 test ===")
    train, test = train_test_split(np.arange(len(y)), test_size=0.2, random_state=0)
    for name, model in models.items():
        report(name, model.fit(X[train], y[train]).predict(X[test]), y[test], box[test])

    print("\n=== Leave-one-out cross-validation: all images ===")
    for name, model in models.items():
        report(name, cross_val_predict(model, X, y, groups=groups, cv=LeaveOneGroupOut()), y, box)


if __name__ == "__main__":
    main()
