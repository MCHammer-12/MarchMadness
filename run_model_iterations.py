#!/usr/bin/env python3
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
RANDOM_STATE = 27
TEST_SIZE = 0.2
TARGET_COL = "TARGET_WIN"
DATASET = ROOT / "game_model_ready_2008_2025.csv"


def build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, str]:
    base_drop = {
        "YEAR",
        "TARGET_WIN",
        "TARGET_MARGIN",
        "SCORE",
        "OPP SCORE",
        "TEAM",
        "OPP TEAM",
        "TEAM NO",
        "OPP TEAM NO",
        "BY YEAR NO",
        "GAME_ID",
    }
    leakage_tokens = [
        "target",
        "score",
        "round",
        "champ",
        "runner",
        "final",
        "elite",
        "sweet",
        "r64",
        "r32",
        "s16",
        "e8",
        "f4",
        "f2",
        "top2",
    ]
    drop_cols = set(c for c in base_drop if c in df.columns)
    for c in df.columns:
        cl = c.lower()
        if any(tok in cl for tok in leakage_tokens):
            drop_cols.add(c)
    X_raw = df.drop(columns=sorted(drop_cols)).copy()
    y = pd.to_numeric(df[TARGET_COL], errors="coerce").astype("Int64")

    numeric_cols = []
    for col in X_raw.columns:
        converted = pd.to_numeric(X_raw[col], errors="coerce")
        if converted.notna().mean() >= 0.9:
            numeric_cols.append(col)
            X_raw[col] = converted

    X_team = X_raw[numeric_cols].copy()
    X_team = X_team.replace([np.inf, -np.inf], np.nan)

    if {"YEAR", "GAME_ID", "TEAM NO"}.issubset(df.columns):
        keys = df[["YEAR", "GAME_ID", "TEAM NO"]].copy()
        keys["__rowid"] = np.arange(len(keys))
        pack = pd.concat([keys, X_team.reset_index(drop=True)], axis=1)

        opp = pack.rename(columns={"TEAM NO": "OPP TEAM NO", "__rowid": "__opp_rowid"})
        opp_rename = {c: f"opp_{c}" for c in X_team.columns}
        opp = opp.rename(columns=opp_rename)

        paired = keys.merge(opp, on=["YEAR", "GAME_ID"], how="left")
        paired = paired[paired["TEAM NO"] != paired["OPP TEAM NO"]].copy()
        paired = paired.sort_values("__rowid").drop_duplicates("__rowid", keep="first")

        opp_cols = [f"opp_{c}" for c in X_team.columns]
        X_opp = paired[opp_cols].reset_index(drop=True)

        X_opp_same = X_opp.copy()
        X_opp_same.columns = X_team.columns
        X_diff = X_team.reset_index(drop=True) - X_opp_same
        X_diff.columns = [f"diff_{c}" for c in X_team.columns]

        X = pd.concat([X_team.reset_index(drop=True), X_opp, X_diff], axis=1)
    else:
        X = X_team.copy()

    X = X.replace([np.inf, -np.inf], np.nan)
    feature_version = "v3_strict_plus_opp_and_diff_features"
    return X, y, feature_version


def make_models() -> dict[str, Pipeline]:
    models: dict[str, Pipeline] = {
        "dummy_most_frequent": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("model", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "logistic_regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=600,
                        max_depth=None,
                        min_samples_leaf=1,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "lightgbm": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    LGBMClassifier(
                        n_estimators=600,
                        learning_rate=0.03,
                        num_leaves=31,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                        verbose=-1,
                    ),
                ),
            ]
        ),
    }
    return models


def evaluate(y_true: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray | None) -> dict[str, float]:
    out: dict[str, float] = {
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_f1": float(f1_score(y_true, y_pred)),
    }
    if y_proba is not None:
        out["test_roc_auc"] = float(roc_auc_score(y_true, y_proba))
        out["test_log_loss"] = float(log_loss(y_true, y_proba))
    else:
        out["test_roc_auc"] = np.nan
        out["test_log_loss"] = np.nan
    return out


def main() -> None:
    df = pd.read_csv(DATASET, encoding="utf-8-sig")
    X, y, feature_version = build_feature_matrix(df)

    valid = y.notna()
    X = X.loc[valid].copy()
    y = y.loc[valid].astype(int)

    if {"YEAR", "GAME_ID"}.issubset(df.columns):
        groups_all = (df["YEAR"].astype(str) + "_" + df["GAME_ID"].astype(str)).loc[valid]
        gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
        train_idx, test_idx = next(gss.split(X, y, groups=groups_all))
        X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
        y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()
        split_notes = "80/20 group split by YEAR+GAME_ID, held-out test only"
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,
        )
        split_notes = "80/20 stratified split, held-out test only"

    split_train = pd.DataFrame({"index": X_train.index})
    split_test = pd.DataFrame({"index": X_test.index})
    split_train.to_csv(ROOT / "train_indices_80_20_rs27.csv", index=False, encoding="utf-8-sig")
    split_test.to_csv(ROOT / "test_indices_80_20_rs27.csv", index=False, encoding="utf-8-sig")

    models = make_models()
    rows = []
    fitted_models: dict[str, Pipeline] = {}

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = None
        if hasattr(pipe, "predict_proba"):
            y_proba = pipe.predict_proba(X_test)[:, 1]
        metrics = evaluate(y_test, y_pred, y_proba)
        row = {
            "run_id": f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{name}",
            "model_name": name,
            "feature_set_version": feature_version,
            "random_state": RANDOM_STATE,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "test_accuracy": metrics["test_accuracy"],
            "test_roc_auc": metrics["test_roc_auc"],
            "test_f1": metrics["test_f1"],
            "test_log_loss": metrics["test_log_loss"],
            "notes": split_notes,
        }
        rows.append(row)
        fitted_models[name] = pipe

    results = pd.DataFrame(rows).sort_values(
        by=["test_accuracy", "test_roc_auc", "test_f1"], ascending=False
    )
    results_path = ROOT / "results.csv"
    results.to_csv(results_path, index=False, encoding="utf-8-sig")

    best_name = results.iloc[0]["model_name"]
    best_model = fitted_models[best_name]
    best_model_path = ROOT / "best_model_rs27.joblib"
    joblib.dump(best_model, best_model_path)

    metadata = {
        "dataset": DATASET.name,
        "feature_set_version": feature_version,
        "target": TARGET_COL,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "best_model_name": best_name,
        "best_model_path": best_model_path.name,
        "results_path": results_path.name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(ROOT / "experiment_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved {results_path.name}")
    print(f"Saved {best_model_path.name} (best model: {best_name})")
    print("Saved train/test indices and experiment metadata")
    print(results[["model_name", "test_accuracy", "test_roc_auc", "test_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
