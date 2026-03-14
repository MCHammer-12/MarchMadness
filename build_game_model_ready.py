#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
GAME_KEYS = ["YEAR", "BY YEAR NO", "TEAM NO"]
PAIR_KEYS = ["YEAR", "BY YEAR NO"]


def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].fillna("").astype(str).str.strip()
    return df


def is_mostly_numeric(series: pd.Series, threshold: float = 0.85) -> bool:
    non_empty = series[series.ne("")]
    if non_empty.empty:
        return False
    numeric = pd.to_numeric(non_empty, errors="coerce")
    return float(numeric.notna().mean()) >= threshold


def main() -> None:
    game = load_csv(ROOT / "game_master_march_madness_2008_2025.csv")
    game = game.drop_duplicates(GAME_KEYS, keep="first").copy()
    game["BY YEAR NO"] = pd.to_numeric(game["BY YEAR NO"], errors="coerce")
    game = game.sort_values(["YEAR", "BY YEAR NO"], ascending=[True, False]).reset_index(drop=True)
    game["ROW_IN_YEAR"] = game.groupby("YEAR").cumcount()
    game["GAME_ID"] = (game["ROW_IN_YEAR"] // 2).astype("Int64")

    group_sizes = game.groupby(["YEAR", "GAME_ID"]).size()
    if int((group_sizes != 2).sum()) > 0:
        bad = int((group_sizes != 2).sum())
        raise ValueError(f"Expected 2 rows per derived game, found {bad} pair(s) with different counts")

    opp = game[
        ["YEAR", "GAME_ID", "TEAM NO", "TEAM", "SEED", "SCORE"]
    ].rename(
        columns={
            "TEAM NO": "OPP TEAM NO",
            "TEAM": "OPP TEAM",
            "SEED": "OPP SEED",
            "SCORE": "OPP SCORE",
        }
    )
    model = game.merge(opp, on=["YEAR", "GAME_ID"], how="left")
    model = model[model["TEAM NO"] != model["OPP TEAM NO"]].copy()

    for col in ["SCORE", "OPP SCORE", "SEED", "OPP SEED"]:
        model[col] = pd.to_numeric(model[col], errors="coerce")
    model["TARGET_WIN"] = (model["SCORE"] > model["OPP SCORE"]).astype("Int64")
    model["TARGET_MARGIN"] = (model["SCORE"] - model["OPP SCORE"]).astype("Float64")
    model["SEED_DIFF"] = (model["SEED"] - model["OPP SEED"]).astype("Float64")

    banned_tokens = [
        "team_tm_",
        "team_tl_",
        "team_tsim_",
        "team_upset_count_",
        "team_upset_seed_",
        "team_seedres_",
        "team_confhist_",
        "team_teamhist_",
        "team_round",
        "team_current round",
        "team_ap_last_reported_w",
        "team_ap_last_reported_l",
    ]
    keep_fixed = [
        "YEAR",
        "BY YEAR NO",
        "GAME_ID",
        "TEAM NO",
        "TEAM",
        "SEED",
        "CURRENT ROUND",
        "SCORE",
        "OPP TEAM NO",
        "OPP TEAM",
        "OPP SEED",
        "OPP SCORE",
        "TARGET_WIN",
        "TARGET_MARGIN",
        "SEED_DIFF",
        "loc_GAME CITY",
        "loc_GAME STATE",
        "loc_GAME TIME ZONE",
        "loc_DIRECTION",
        "loc_DISTANCE (MI)",
        "loc_TIME ZONES CROSSED VALUE",
    ]

    team_feature_cols = []
    for col in model.columns:
        if not col.startswith("team_"):
            continue
        lcol = col.lower()
        if any(tok in lcol for tok in banned_tokens):
            continue
        if col in {"team_TEAM", "team_TEAM NO"}:
            continue
        if is_mostly_numeric(model[col]):
            team_feature_cols.append(col)

    selected = [c for c in keep_fixed if c in model.columns] + team_feature_cols
    model = model[selected].copy()

    numeric_cols = [c for c in team_feature_cols if c in model.columns]
    for col in numeric_cols + ["loc_DISTANCE (MI)", "loc_TIME ZONES CROSSED VALUE"]:
        if col in model.columns:
            model[col] = pd.to_numeric(model[col], errors="coerce")

    output = ROOT / "game_model_ready_2008_2025.csv"
    model.to_csv(output, index=False, encoding="utf-8-sig")

    qa = pd.DataFrame(
        {
            "metric": [
                "rows",
                "columns",
                "target_win_nulls",
                "target_margin_nulls",
                "numeric_team_features",
            ],
            "value": [
                len(model),
                len(model.columns),
                int(model["TARGET_WIN"].isna().sum()),
                int(model["TARGET_MARGIN"].isna().sum()),
                len(team_feature_cols),
            ],
        }
    )
    qa.to_csv(ROOT / "game_model_ready_2008_2025_qa.csv", index=False, encoding="utf-8-sig")

    print(
        f"Wrote game_model_ready_2008_2025.csv with {len(model)} rows and {len(model.columns)} columns"
    )
    print(f"Selected {len(team_feature_cols)} numeric team-level feature columns")


if __name__ == "__main__":
    main()
