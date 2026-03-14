#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "game_model_ready_2008_2025.csv"
RANDOM_STATE = 27
TEST_SIZE = 0.2
TARGET = "TARGET_WIN"


def is_numeric_series(s: pd.Series, threshold: float = 0.9) -> tuple[bool, pd.Series]:
    v = pd.to_numeric(s, errors="coerce")
    return (float(v.notna().mean()) >= threshold), v


def build_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, np.ndarray, np.ndarray]:
    y = pd.to_numeric(df[TARGET], errors="coerce").astype("Int64")
    valid = y.notna()
    y = y.loc[valid].astype(int).reset_index(drop=True)
    groups = (
        df.loc[valid, "YEAR"].astype(str).reset_index(drop=True)
        + "_"
        + df.loc[valid, "GAME_ID"].astype(str).reset_index(drop=True)
    )
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    idx = np.arange(len(y))
    train_idx, test_idx = next(gss.split(idx.reshape(-1, 1), y, groups=groups))
    return df.loc[valid].reset_index(drop=True), y, train_idx, test_idx


def feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    cols = list(df.columns)
    base_drop = {"TARGET_WIN", "TARGET_MARGIN", "SCORE", "OPP SCORE", "BY YEAR NO", "GAME_ID"}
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

    score_cols = [c for c in cols if "score" in c.lower()]
    round_cols = [c for c in cols if "round" in c.lower()]
    leakage_cols = [c for c in cols if any(t in c.lower() for t in leakage_tokens)]

    baseline_cols = [c for c in cols if c not in base_drop and c not in leakage_cols]
    with_round_cols = [c for c in cols if c not in base_drop and c not in score_cols]
    with_score_cols = [c for c in cols if c not in base_drop and c not in round_cols]
    with_both_cols = [c for c in cols if c not in {"TARGET_WIN", "TARGET_MARGIN", "BY YEAR NO", "GAME_ID"}]

    out = {
        "baseline_safe": baseline_cols,
        "with_round": with_round_cols,
        "with_score": with_score_cols,
        "with_score_and_round": with_both_cols,
        "score_only": [c for c in cols if c in score_cols and c not in {"TARGET_WIN", "TARGET_MARGIN"}],
        "round_only": [c for c in cols if c in round_cols and c not in {"TARGET_WIN", "TARGET_MARGIN"}],
    }
    return out


def to_numeric_frame(df: pd.DataFrame, use_cols: list[str]) -> pd.DataFrame:
    X = df[use_cols].copy()
    keep = []
    for c in X.columns:
        ok, v = is_numeric_series(X[c], threshold=0.9)
        if ok:
            X[c] = v
            keep.append(c)
    X = X[keep].replace([np.inf, -np.inf], np.nan)
    return X


def run_eval(X: pd.DataFrame, y: pd.Series, tr: np.ndarray, te: np.ndarray) -> dict[str, float]:
    pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)),
        ]
    )
    pipe.fit(X.iloc[tr], y.iloc[tr])
    pred = pipe.predict(X.iloc[te])
    proba = pipe.predict_proba(X.iloc[te])[:, 1]
    return {
        "test_accuracy": float(accuracy_score(y.iloc[te], pred)),
        "test_f1": float(f1_score(y.iloc[te], pred)),
        "test_roc_auc": float(roc_auc_score(y.iloc[te], proba)),
        "n_features": int(X.shape[1]),
    }


def main() -> None:
    raw = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df, y, tr, te = build_split(raw)
    fsets = feature_sets(df)

    rows = []
    for name, cols in fsets.items():
        X = to_numeric_frame(df, cols)
        if X.shape[1] == 0:
            rows.append(
                {
                    "scenario": name,
                    "test_accuracy": np.nan,
                    "test_f1": np.nan,
                    "test_roc_auc": np.nan,
                    "n_features": 0,
                }
            )
            continue
        metrics = run_eval(X, y, tr, te)
        rows.append({"scenario": name, **metrics})

    results = pd.DataFrame(rows).sort_values("test_accuracy", ascending=False)
    out_csv = ROOT / "leakage_audit_results.csv"
    results.to_csv(out_csv, index=False, encoding="utf-8-sig")

    baseline_acc = float(results.loc[results["scenario"] == "baseline_safe", "test_accuracy"].iloc[0])
    score_acc = float(results.loc[results["scenario"] == "with_score", "test_accuracy"].iloc[0])
    round_acc = float(results.loc[results["scenario"] == "with_round", "test_accuracy"].iloc[0])
    both_acc = float(results.loc[results["scenario"] == "with_score_and_round", "test_accuracy"].iloc[0])

    summary = {
        "split": {
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "grouped_by": "YEAR + GAME_ID",
            "train_rows": int(len(tr)),
            "test_rows": int(len(te)),
        },
        "conclusion": {
            "baseline_safe_accuracy": baseline_acc,
            "with_score_accuracy": score_acc,
            "with_round_accuracy": round_acc,
            "with_score_and_round_accuracy": both_acc,
            "score_lift_over_baseline": score_acc - baseline_acc,
            "round_lift_over_baseline": round_acc - baseline_acc,
            "both_lift_over_baseline": both_acc - baseline_acc,
        },
        "interpretation": "Large lifts when score/round are included indicate leakage risk for pre-game prediction.",
    }
    out_json = ROOT / "leakage_audit_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    out_md = ROOT / "leakage_audit_report.md"
    table_txt = results.to_string(index=False)
    md = [
        "# Leakage Audit Report",
        "",
        f"- Dataset: `{DATA_PATH.name}`",
        f"- Split: grouped 80/20 by `YEAR + GAME_ID`, `random_state={RANDOM_STATE}`",
        "",
        "## Results",
        "",
        "```text",
        table_txt,
        "```",
        "",
        "## Conclusion",
        "",
        f"- Baseline leakage-safe accuracy: **{baseline_acc:.4f}**",
        f"- With score columns: **{score_acc:.4f}** (lift {score_acc - baseline_acc:+.4f})",
        f"- With round columns: **{round_acc:.4f}** (lift {round_acc - baseline_acc:+.4f})",
        f"- With score + round columns: **{both_acc:.4f}** (lift {both_acc - baseline_acc:+.4f})",
        "",
        "Large positive lifts from score/round indicate these fields leak post-outcome information for pre-game prediction.",
    ]
    out_md.write_text("\n".join(md), encoding="utf-8")

    print(f"Wrote {out_csv.name}")
    print(f"Wrote {out_json.name}")
    print(f"Wrote {out_md.name}")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
