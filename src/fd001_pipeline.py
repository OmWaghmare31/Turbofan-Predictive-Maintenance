"""NASA C-MAPSS FD001 predictive-maintenance pipeline.

Steps
-----
1. Load train_FD001.txt
2. RUL = max_cycle - cycle ; failure_within_30 = (RUL <= 30)
3. Active sensors = sensors with std > 1e-6
4. Rolling window (5) mean and std per engine on active sensors
5. GroupShuffleSplit by engine_id (test_size=0.20, random_state=42)
6. RandomForestClassifier
7. Precision / recall / F1 / ROC-AUC / classification report / confusion matrix
8. Test evaluation on test_FD001.txt with true RUL from RUL_FD001.txt
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_PATH = DATA_DIR / "train_FD001.txt"
TEST_PATH = DATA_DIR / "test_FD001.txt"
RUL_PATH = DATA_DIR / "RUL_FD001.txt"

COLUMNS = (
    ["engine_id", "cycle"]
    + ["setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]

FAILURE_WINDOW = 30
ROLLING_WINDOW = 5
STD_EPS = 1e-6
TEST_SIZE = 0.20
RANDOM_STATE = 42
ALERT_THRESHOLD = 0.30
WARNING_FACTOR = 0.6  # YELLOW band starts at 0.6 * threshold (0.18)

RF_PARAMS = dict(
    n_estimators=200,
    max_depth=12,
    min_samples_leaf=3,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_data(path: Path | str = TRAIN_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    return df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)


def add_targets(df: pd.DataFrame, window: int = FAILURE_WINDOW) -> pd.DataFrame:
    df = df.copy()
    df["max_cycle"] = df.groupby("engine_id")["cycle"].transform("max")
    df["RUL"] = df["max_cycle"] - df["cycle"]
    df["failure_within_30"] = (df["RUL"] <= window).astype(int)
    return df


def load_test_with_labels(
    test_path: Path | str = TEST_PATH, rul_path: Path | str = RUL_PATH,
    window: int = FAILURE_WINDOW,
) -> pd.DataFrame:
    """Test engines stop before failure. RUL_FD001.txt line i is the true RUL of
    engine i at its last observed test cycle, so for every row:
        RUL = true_RUL_at_last_cycle + (last_test_cycle - cycle)
    """
    test = load_data(test_path)
    rul_last = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["RUL_at_last_cycle"])
    engines = np.sort(test["engine_id"].unique())
    if len(rul_last) != len(engines):
        raise ValueError(f"{len(rul_last)} RUL values for {len(engines)} test engines")
    rul_last["engine_id"] = engines  # line i -> engine i (engines are 1..100)
    test = test.merge(rul_last, on="engine_id", how="left")
    test["last_test_cycle"] = test.groupby("engine_id")["cycle"].transform("max")
    test["RUL"] = test["RUL_at_last_cycle"] + test["last_test_cycle"] - test["cycle"]
    test["failure_within_30"] = (test["RUL"] <= window).astype(int)
    return test


def active_sensors(df: pd.DataFrame, eps: float = STD_EPS) -> tuple[list[str], pd.Series]:
    stds = df[SENSOR_COLS].std()
    return [c for c in SENSOR_COLS if stds[c] > eps], stds


def add_rolling_features(
    df: pd.DataFrame, sensors: list[str], window: int = ROLLING_WINDOW
) -> tuple[pd.DataFrame, list[str]]:
    """Per-engine trailing rolling mean/std (uses only current and past cycles)."""
    df = df.copy()
    roll = df.groupby("engine_id", sort=False)[sensors].rolling(window, min_periods=1)
    means = roll.mean().reset_index(level=0, drop=True).add_suffix(f"_mean_{window}")
    stds = roll.std().reset_index(level=0, drop=True).add_suffix(f"_std_{window}")
    # First cycle of each engine has no std (single observation) -> 0
    stds = stds.fillna(0.0)
    df = pd.concat([df, means.loc[df.index], stds.loc[df.index]], axis=1)
    rolling_cols = list(means.columns) + list(stds.columns)
    return df, rolling_cols


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
@dataclass
class PipelineResult:
    df: pd.DataFrame
    sensors: list[str]
    sensor_stds: pd.Series
    feature_cols: list[str]
    train_idx: np.ndarray
    val_idx: np.ndarray
    model: RandomForestClassifier
    y_val: pd.Series
    y_prob: np.ndarray
    metrics: dict = field(default_factory=dict)
    validation: pd.DataFrame | None = None
    test: pd.DataFrame | None = None          # all test rows + predictions
    test_latest: pd.DataFrame | None = None   # last cycle of each test engine
    test_metrics: dict = field(default_factory=dict)


def split_by_engine(df: pd.DataFrame, feature_cols: list[str]):
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    return next(gss.split(df[feature_cols], df["failure_within_30"], groups=df["engine_id"]))


def evaluate(y_true, y_prob, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": threshold,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "confusion_matrix": cm,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "report": classification_report(
            y_true, y_pred, target_names=["Normal (0)", "Failure<=30 (1)"], digits=4
        ),
    }


def alert_level(prob: float, threshold: float = ALERT_THRESHOLD) -> str:
    if prob >= threshold:
        return "RED"
    if prob >= threshold * WARNING_FACTOR:
        return "YELLOW"
    return "GREEN"


def predict_frame(model, df: pd.DataFrame, feature_cols: list[str],
                  threshold: float = ALERT_THRESHOLD) -> pd.DataFrame:
    out = df[["engine_id", "cycle", "RUL", "failure_within_30"]].copy()
    out["failure_probability"] = model.predict_proba(df[feature_cols])[:, 1]
    out["predicted_failure"] = (out["failure_probability"] >= threshold).astype(int)
    out["alert"] = [alert_level(p, threshold) for p in out["failure_probability"]]
    return out


def evaluate_test(model, sensors: list[str], feature_cols: list[str],
                  test_path: Path | str = TEST_PATH, rul_path: Path | str = RUL_PATH):
    """Score the trained model on test_FD001 using the training-set sensor list.

    Rolling features are computed exactly as in training (per engine, trailing),
    so the last test cycle only sees that engine's own observed history.
    """
    test = load_test_with_labels(test_path, rul_path)
    test, _ = add_rolling_features(test, sensors)
    preds = predict_frame(model, test, feature_cols)
    latest = preds.loc[preds.groupby("engine_id")["cycle"].idxmax()].reset_index(drop=True)
    metrics = {}
    for view, frame in [("last_cycle", latest), ("all_cycles", preds)]:
        for t in (0.50, ALERT_THRESHOLD):
            metrics[f"{view}@{t:.2f}"] = evaluate(frame["failure_within_30"],
                                                  frame["failure_probability"].to_numpy(), t)
    return preds, latest, metrics


def run(path: Path | str = TRAIN_PATH) -> PipelineResult:
    df = add_targets(load_data(path))
    sensors, sensor_stds = active_sensors(df)
    df, rolling_cols = add_rolling_features(df, sensors)
    # Model inputs: current active-sensor readings + rolling mean/std
    feature_cols = sensors + rolling_cols

    train_idx, val_idx = split_by_engine(df, feature_cols)
    X_train, X_val = df.loc[train_idx, feature_cols], df.loc[val_idx, feature_cols]
    y_train, y_val = df.loc[train_idx, "failure_within_30"], df.loc[val_idx, "failure_within_30"]

    model = RandomForestClassifier(**RF_PARAMS).fit(X_train, y_train)
    y_prob = model.predict_proba(X_val)[:, 1]

    metrics = {
        "default_0.50": evaluate(y_val, y_prob, 0.50),
        f"alert_{ALERT_THRESHOLD:.2f}": evaluate(y_val, y_prob, ALERT_THRESHOLD),
    }

    validation = df.loc[val_idx, ["engine_id", "cycle", "RUL", "failure_within_30"]].copy()
    validation["failure_probability"] = y_prob
    validation["alert"] = [alert_level(p) for p in y_prob]

    test, test_latest, test_metrics = evaluate_test(model, sensors, feature_cols)

    return PipelineResult(
        df=df, sensors=sensors, sensor_stds=sensor_stds, feature_cols=feature_cols,
        train_idx=train_idx, val_idx=val_idx, model=model,
        y_val=y_val, y_prob=y_prob, metrics=metrics, validation=validation,
        test=test, test_latest=test_latest, test_metrics=test_metrics,
    )
