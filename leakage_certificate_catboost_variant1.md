# Leakage Certificate: CatBoost Variant 1

- Status: **PASS**
- Dataset: `game_model_ready_2008_2025.csv`
- Split: grouped 80/20 by `YEAR + GAME_ID` with `random_state=27`

## Checks
- forbidden_token_columns_in_features: PASS
- score_or_round_columns_in_features: PASS
- row_index_overlap_train_test: PASS
- group_overlap_train_test: PASS
- target_column_in_features: PASS

## Details
- Feature count: 893
- Categorical feature count: 182
- Forbidden token columns in features: 0
- Score/Round columns in features: 0
- Train rows: 1712
- Test rows: 428
- Group overlap count: 0
- Row overlap count: 0

Interpretation: PASS means the current Variant 1 feature matrix and split configuration do not show direct score/round/target leakage and do not leak game groups across train/test.