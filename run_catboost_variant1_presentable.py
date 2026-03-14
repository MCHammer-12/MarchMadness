#!/usr/bin/env python3
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "game_model_ready_2008_2025.csv"
RANDOM_STATE = 27
TEST_SIZE = 0.2


def build_leakage_safe_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series, list[str]]:
    base_drop = {"TARGET_WIN", "TARGET_MARGIN", "SCORE", "OPP SCORE", "BY YEAR NO"}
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

    X = df.drop(columns=sorted(drop_cols)).copy()
    y = pd.to_numeric(df["TARGET_WIN"], errors="coerce").astype("Int64")
    groups = df["YEAR"].astype(str) + "_" + df["GAME_ID"].astype(str)

    if "GAME_ID" in X.columns:
        X = X.drop(columns=["GAME_ID"])

    cat_cols: list[str] = []
    for c in X.columns:
        numeric = pd.to_numeric(X[c], errors="coerce")
        if numeric.notna().mean() >= 0.9:
            X[c] = numeric
        else:
            cat_cols.append(c)
            X[c] = X[c].astype(str).fillna("MISSING")

    X = X.replace([np.inf, -np.inf], np.nan)
    return X, y, groups, cat_cols


def main() -> None:
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    X, y, groups, cat_cols = build_leakage_safe_matrix(df)

    valid = y.notna()
    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].astype(int).reset_index(drop=True)
    groups = groups.loc[valid].reset_index(drop=True)

    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    cat_idx = [X.columns.get_loc(c) for c in cat_cols]
    model = CatBoostClassifier(
        random_state=RANDOM_STATE,
        iterations=300,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=3.0,
        loss_function="Logloss",
        verbose=False,
    )
    model.fit(X_train, y_train, cat_features=cat_idx)

    pred = model.predict(X_test).astype(int)
    proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model_name": "catboost_variant1_presentable",
        "feature_set_version": "v4_catboost_leakage_safe_with_categorical",
        "random_state": RANDOM_STATE,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "test_accuracy": float(accuracy_score(y_test, pred)),
        "test_precision": float(precision_score(y_test, pred)),
        "test_recall": float(recall_score(y_test, pred)),
        "test_f1": float(f1_score(y_test, pred)),
        "test_roc_auc": float(roc_auc_score(y_test, proba)),
        "test_log_loss": float(log_loss(y_test, proba)),
        "notes": "80/20 grouped held-out split by YEAR+GAME_ID; leakage-token filtered",
    }

    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(ROOT / "results_presentable_catboost_variant1.csv", index=False, encoding="utf-8-sig")

    cm = confusion_matrix(y_test, pred)
    cm_df = pd.DataFrame(cm, index=["actual_0", "actual_1"], columns=["pred_0", "pred_1"])
    cm_df.to_csv(ROOT / "confusion_matrix_catboost_variant1.csv", encoding="utf-8-sig")

    report_txt = classification_report(y_test, pred, digits=4)
    with open(ROOT / "classification_report_catboost_variant1.txt", "w", encoding="utf-8") as f:
        f.write(report_txt + "\n")

    preds_out = pd.DataFrame(
        {
            "row_index": test_idx,
            "actual": y_test.values,
            "predicted": pred,
            "predicted_win_probability": proba,
        }
    )
    preds_out.to_csv(ROOT / "test_predictions_catboost_variant1.csv", index=False, encoding="utf-8-sig")

    joblib.dump(model, ROOT / "best_model_catboost_variant1.joblib")

    meta = {
        "dataset": DATA_PATH.name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "artifacts": {
            "metrics_csv": "results_presentable_catboost_variant1.csv",
            "confusion_matrix_csv": "confusion_matrix_catboost_variant1.csv",
            "classification_report_txt": "classification_report_catboost_variant1.txt",
            "test_predictions_csv": "test_predictions_catboost_variant1.csv",
            "model_file": "best_model_catboost_variant1.joblib",
        },
    }
    with open(ROOT / "presentable_variant1_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Saved presentable artifacts for CatBoost Variant 1")
    print(f"Test accuracy: {metrics['test_accuracy']:.4f}")
    print(f"Test ROC-AUC: {metrics['test_roc_auc']:.4f}")


if __name__ == "__main__":
    main()
