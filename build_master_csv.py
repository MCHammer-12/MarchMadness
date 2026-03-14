#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parent
KEYS = ["YEAR", "TEAM NO"]


def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].fillna("").astype(str).str.strip()
    return df


def normalize_name(value: str) -> str:
    return (
        value.lower()
        .replace(".", "")
        .replace("&", "and")
        .replace("-", " ")
        .replace("'", "")
        .replace("  ", " ")
        .strip()
    )


def dedupe_by_keys(df: pd.DataFrame, keys: Iterable[str]) -> pd.DataFrame:
    return df.drop_duplicates(list(keys), keep="first").copy()


def prefix_columns(df: pd.DataFrame, prefix: str, keep: Iterable[str]) -> pd.DataFrame:
    keep_set = set(keep)
    rename_map = {c: f"{prefix}{c}" for c in df.columns if c not in keep_set}
    return df.rename(columns=rename_map)


def ensure_unique(df: pd.DataFrame, keys: Iterable[str], name: str) -> None:
    dupes = int(df.duplicated(list(keys)).sum())
    if dupes:
        raise ValueError(f"{name} has {dupes} duplicate rows on keys {list(keys)}")


def merge_team_year(
    master: pd.DataFrame,
    path: Path,
    prefix: str,
    fallback_name_key: bool = False,
) -> pd.DataFrame:
    src = load_csv(path)
    if "TEAM" in src.columns:
        src["TEAM_NORM"] = src["TEAM"].map(normalize_name)

    if "TEAM NO" in src.columns:
        empty_team_no = src["TEAM NO"].eq("").sum()
        if empty_team_no and fallback_name_key:
            src_no = src[src["TEAM NO"].ne("")].copy()
            src_no = dedupe_by_keys(src_no, KEYS)
            src_no = prefix_columns(src_no, prefix, keep=KEYS)
            master = master.merge(src_no, on=KEYS, how="left")

            src_nm = src[src["TEAM NO"].eq("")].copy()
            src_nm = dedupe_by_keys(src_nm, ["YEAR", "TEAM_NORM"])
            src_nm = prefix_columns(src_nm, prefix, keep=["YEAR", "TEAM_NORM"])
            master = master.merge(src_nm, on=["YEAR", "TEAM_NORM"], how="left")
        else:
            src = dedupe_by_keys(src, KEYS)
            src = prefix_columns(src, prefix, keep=KEYS)
            master = master.merge(src, on=KEYS, how="left")
    return master


def aggregate_ap_poll(path: Path) -> pd.DataFrame:
    df = load_csv(path)
    if "TEAM" in df.columns:
        df["TEAM_NORM"] = df["TEAM"].map(normalize_name)
    for col in ["WEEK", "AP RANK", "AP VOTES", "W", "L"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    grouped = (
        df.sort_values(["YEAR", "TEAM_NORM", "WEEK"])
        .groupby(["YEAR", "TEAM_NORM"], as_index=False)
        .agg(
            ap_weeks_ranked=("WEEK", "count"),
            ap_first_week=("WEEK", "min"),
            ap_last_week=("WEEK", "max"),
            ap_best_rank=("AP RANK", "min"),
            ap_worst_rank=("AP RANK", "max"),
            ap_avg_rank=("AP RANK", "mean"),
            ap_avg_votes=("AP VOTES", "mean"),
            ap_last_week_rank=("AP RANK", "last"),
            ap_last_week_votes=("AP VOTES", "last"),
            ap_last_reported_w=("W", "last"),
            ap_last_reported_l=("L", "last"),
        )
    )
    for c in grouped.columns:
        if c.startswith("ap_"):
            grouped[c] = grouped[c].round(4)
    return grouped


def aggregate_upset_seed_info(path: Path) -> pd.DataFrame:
    df = load_csv(path)
    for col in ["SEED WON", "SEED LOST", "SEED DIFF"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    agg = (
        df.groupby("YEAR", as_index=False)
        .agg(
            upset_seed_rows=("SEED DIFF", "count"),
            upset_seed_avg_diff=("SEED DIFF", "mean"),
            upset_seed_max_diff=("SEED DIFF", "max"),
            upset_seed_avg_winner_seed=("SEED WON", "mean"),
            upset_seed_avg_loser_seed=("SEED LOST", "mean"),
        )
        .round(4)
    )
    return agg


def aggregate_tournament_matchups(path: Path) -> pd.DataFrame:
    df = load_csv(path)
    df["SCORE"] = pd.to_numeric(df.get("SCORE"), errors="coerce")
    agg = (
        df.groupby(KEYS, as_index=False)
        .agg(
            tm_game_rows=("BY YEAR NO", "count"),
            tm_total_score=("SCORE", "sum"),
            tm_avg_score=("SCORE", "mean"),
            tm_max_score=("SCORE", "max"),
            tm_min_score=("SCORE", "min"),
            tm_round_max=("ROUND", "max"),
            tm_current_round_max=("CURRENT ROUND", "max"),
        )
        .round(4)
    )
    return agg


def aggregate_tournament_locations(path: Path) -> pd.DataFrame:
    df = load_csv(path)
    numeric_cols = [
        "DISTANCE (KM)",
        "DISTANCE (MI)",
        "TIME ZONES CROSSED VALUE",
        "LATITUDE DIFF",
        "LONGITUDE DIFF",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df.get(col), errors="coerce")
    agg = (
        df.groupby(KEYS, as_index=False)
        .agg(
            tl_game_rows=("BY YEAR NO", "count"),
            tl_avg_distance_km=("DISTANCE (KM)", "mean"),
            tl_avg_distance_mi=("DISTANCE (MI)", "mean"),
            tl_max_distance_mi=("DISTANCE (MI)", "max"),
            tl_avg_tz_crossed=("TIME ZONES CROSSED VALUE", "mean"),
            tl_max_tz_crossed=("TIME ZONES CROSSED VALUE", "max"),
            tl_avg_lat_diff=("LATITUDE DIFF", "mean"),
            tl_avg_lon_diff=("LONGITUDE DIFF", "mean"),
        )
        .round(4)
    )
    return agg


def main() -> None:
    base_path = ROOT / "KenPom Barttorvik.csv"
    master = load_csv(base_path)
    master["TEAM_NORM"] = master["TEAM"].map(normalize_name)
    master = dedupe_by_keys(master, KEYS)
    ensure_unique(master, KEYS, "base master")

    team_year_sources = [
        ("538 Ratings.csv", "fivethirtyeight_"),
        ("Barttorvik Away-Neutral.csv", "bart_away_neutral_"),
        ("Barttorvik Away.csv", "bart_away_"),
        ("Barttorvik Home.csv", "bart_home_"),
        ("Barttorvik Neutral.csv", "bart_neutral_"),
        ("EvanMiya.csv", "ev_"),
        ("Heat Check Ratings.csv", "heat_rating_"),
        ("Heat Check Tournament Index.csv", "heat_index_"),
        ("KenPom Preseason.csv", "kp_pre_"),
        ("Public Picks.csv", "pubpicks_"),
        ("RPPF Preseason Ratings.csv", "rppf_pre_"),
        ("RPPF Ratings.csv", "rppf_"),
        ("Resumes.csv", "resume_"),
        ("Shooting Splits.csv", "shoot_"),
        ("TeamRankings Away.csv", "tr_away_"),
        ("TeamRankings Home.csv", "tr_home_"),
        ("TeamRankings Neutral.csv", "tr_neutral_"),
        ("TeamRankings.csv", "tr_"),
        ("Teamsheet Ranks.csv", "ts_"),
    ]
    for filename, prefix in team_year_sources:
        master = merge_team_year(
            master,
            ROOT / filename,
            prefix=prefix,
            fallback_name_key=filename in {"Teamsheet Ranks.csv"},
        )

    ap_agg = aggregate_ap_poll(ROOT / "AP Poll Data.csv")
    master = master.merge(ap_agg, on=["YEAR", "TEAM_NORM"], how="left")

    zteams = load_csv(ROOT / "Z Rating Teams.csv")
    zteams = zteams.rename(columns={"TYPE": "Z_TYPE"})
    zpivot = (
        zteams.pivot_table(
            index=KEYS,
            columns="Z_TYPE",
            values=["Z RATING RANK", "SEED LIST", "Z RATING"],
            aggfunc="first",
        )
        .sort_index(axis=1)
        .reset_index()
    )
    zpivot.columns = [
        "_".join(str(x) for x in col if str(x) != "").strip("_").lower().replace(" ", "_")
        for col in zpivot.columns.to_flat_index()
    ]
    rename_back = {}
    if "year" in zpivot.columns:
        rename_back["year"] = "YEAR"
    if "team_no" in zpivot.columns:
        rename_back["team_no"] = "TEAM NO"
    if rename_back:
        zpivot = zpivot.rename(columns=rename_back)
    master = master.merge(zpivot, on=KEYS, how="left")

    conf_sources = [
        ("Conference Stats.csv", "conf_"),
        ("Conference Stats Home.csv", "conf_home_"),
        ("Conference Stats Away.csv", "conf_away_"),
        ("Conference Stats Neutral.csv", "conf_neutral_"),
        ("Conference Stats Away Neutral.csv", "conf_away_neutral_"),
        ("RPPF Conference Ratings.csv", "conf_rppf_"),
    ]
    for filename, prefix in conf_sources:
        conf = load_csv(ROOT / filename)
        conf = dedupe_by_keys(conf, ["YEAR", "CONF ID"])
        conf = prefix_columns(conf, prefix, keep=["YEAR", "CONF ID"])
        master = master.merge(conf, on=["YEAR", "CONF ID"], how="left")

    year_sources = [
        (ROOT / "Upset Count.csv", "upset_count_"),
    ]
    for path, prefix in year_sources:
        ydf = load_csv(path)
        ydf = dedupe_by_keys(ydf, ["YEAR"])
        ydf = prefix_columns(ydf, prefix, keep=["YEAR"])
        master = master.merge(ydf, on="YEAR", how="left")

    upset_info = aggregate_upset_seed_info(ROOT / "Upset Seed Info.csv")
    master = master.merge(upset_info, on="YEAR", how="left")

    seed_results = load_csv(ROOT / "Seed Results.csv")
    seed_results = dedupe_by_keys(seed_results, ["SEED"])
    seed_results = prefix_columns(seed_results, "seedres_", keep=["SEED"])
    master = master.merge(seed_results, on="SEED", how="left")

    conf_results = load_csv(ROOT / "Conference Results.csv")
    conf_results = dedupe_by_keys(conf_results, ["CONF ID"])
    conf_results = prefix_columns(conf_results, "confhist_", keep=["CONF ID"])
    master = master.merge(conf_results, on="CONF ID", how="left")

    team_results = load_csv(ROOT / "Team Results.csv")
    team_results = dedupe_by_keys(team_results, ["TEAM ID"])
    team_results = prefix_columns(team_results, "teamhist_", keep=["TEAM ID"])
    master = master.merge(team_results, on="TEAM ID", how="left")

    tm_agg = aggregate_tournament_matchups(ROOT / "Tournament Matchups.csv")
    master = master.merge(tm_agg, on=KEYS, how="left")

    tl_agg = aggregate_tournament_locations(ROOT / "Tournament Locations.csv")
    master = master.merge(tl_agg, on=KEYS, how="left")

    tsim = load_csv(ROOT / "Tournament Simulation.csv")
    tsim = dedupe_by_keys(tsim, KEYS)
    tsim = prefix_columns(tsim, "tsim_", keep=KEYS)
    master = master.merge(tsim, on=KEYS, how="left")

    ensure_unique(master, KEYS, "final master")

    output_csv = ROOT / "master_march_madness_2008_2025.csv"
    master.to_csv(output_csv, index=False, encoding="utf-8-sig")

    qa = pd.DataFrame(
        {
            "metric": ["rows", "columns", "duplicate_year_team_no_rows"],
            "value": [
                len(master),
                len(master.columns),
                int(master.duplicated(KEYS).sum()),
            ],
        }
    )
    qa_path = ROOT / "master_march_madness_2008_2025_qa.csv"
    qa.to_csv(qa_path, index=False, encoding="utf-8-sig")

    coverage = (
        master.groupby("YEAR", as_index=False)["TEAM NO"]
        .count()
        .rename(columns={"TEAM NO": "team_rows"})
        .sort_values("YEAR")
    )
    coverage_path = ROOT / "master_march_madness_2008_2025_year_coverage.csv"
    coverage.to_csv(coverage_path, index=False, encoding="utf-8-sig")

    print(f"Wrote {output_csv.name} with {len(master)} rows and {len(master.columns)} columns")
    print(f"Wrote {qa_path.name}")
    print(f"Wrote {coverage_path.name}")


if __name__ == "__main__":
    main()
