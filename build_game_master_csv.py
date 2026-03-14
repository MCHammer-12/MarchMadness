#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parent
GAME_KEYS = ["YEAR", "BY YEAR NO", "TEAM NO"]
TEAM_KEYS = ["YEAR", "TEAM NO"]


def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].fillna("").astype(str).str.strip()
    return df


def dedupe_by_keys(df: pd.DataFrame, keys: Iterable[str]) -> pd.DataFrame:
    return df.drop_duplicates(list(keys), keep="first").copy()


def ensure_unique(df: pd.DataFrame, keys: Iterable[str], name: str) -> None:
    dupes = int(df.duplicated(list(keys)).sum())
    if dupes:
        raise ValueError(f"{name} has {dupes} duplicates on keys {list(keys)}")


def prefix_columns(df: pd.DataFrame, prefix: str, keep: Iterable[str]) -> pd.DataFrame:
    keep_set = set(keep)
    rename_map = {c: f"{prefix}{c}" for c in df.columns if c not in keep_set}
    return df.rename(columns=rename_map)


def main() -> None:
    matchups = load_csv(ROOT / "Tournament Matchups.csv")
    matchups = dedupe_by_keys(matchups, GAME_KEYS)
    ensure_unique(matchups, GAME_KEYS, "Tournament Matchups")

    locations = load_csv(ROOT / "Tournament Locations.csv")
    locations = dedupe_by_keys(locations, GAME_KEYS)
    ensure_unique(locations, GAME_KEYS, "Tournament Locations")
    locations = prefix_columns(locations, "loc_", keep=GAME_KEYS)

    game_master = matchups.merge(locations, on=GAME_KEYS, how="left")

    simulation = load_csv(ROOT / "Tournament Simulation.csv")
    simulation = dedupe_by_keys(simulation, TEAM_KEYS)
    simulation = prefix_columns(simulation, "sim_", keep=TEAM_KEYS)
    game_master = game_master.merge(simulation, on=TEAM_KEYS, how="left")

    master_team = load_csv(ROOT / "master_march_madness_2008_2025.csv")
    master_team = dedupe_by_keys(master_team, TEAM_KEYS)
    master_team = prefix_columns(master_team, "team_", keep=TEAM_KEYS)
    game_master = game_master.merge(master_team, on=TEAM_KEYS, how="left")

    ensure_unique(game_master, GAME_KEYS, "game_master")

    output_csv = ROOT / "game_master_march_madness_2008_2025.csv"
    game_master.to_csv(output_csv, index=False, encoding="utf-8-sig")

    qa = pd.DataFrame(
        {
            "metric": [
                "rows",
                "columns",
                "duplicate_year_byyear_team_rows",
                "missing_team_join_rows",
            ],
            "value": [
                len(game_master),
                len(game_master.columns),
                int(game_master.duplicated(GAME_KEYS).sum()),
                int(game_master["team_TEAM"].eq("").sum())
                if "team_TEAM" in game_master.columns
                else "",
            ],
        }
    )
    qa_path = ROOT / "game_master_march_madness_2008_2025_qa.csv"
    qa.to_csv(qa_path, index=False, encoding="utf-8-sig")

    coverage = (
        game_master.groupby("YEAR", as_index=False)["BY YEAR NO"]
        .count()
        .rename(columns={"BY YEAR NO": "game_rows"})
        .sort_values("YEAR")
    )
    coverage_path = ROOT / "game_master_march_madness_2008_2025_year_coverage.csv"
    coverage.to_csv(coverage_path, index=False, encoding="utf-8-sig")

    print(f"Wrote {output_csv.name} with {len(game_master)} rows and {len(game_master.columns)} columns")
    print(f"Wrote {qa_path.name}")
    print(f"Wrote {coverage_path.name}")


if __name__ == "__main__":
    main()
