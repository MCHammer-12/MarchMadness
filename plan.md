# March Madness Modeling Session Context (Resume Guide)

## Current Date Context
- Session date: 2026-03-12
- Working data currently covers 2008-2025 (2020 excluded).

## Data Pipeline Status
Source consolidation is complete.

Created datasets/scripts:
- `build_master_csv.py`
- `master_march_madness_2008_2025.csv`
- `master_march_madness_2008_2025_qa.csv`
- `master_march_madness_2008_2025_year_coverage.csv`
- `build_game_master_csv.py`
- `game_master_march_madness_2008_2025.csv`
- `game_master_march_madness_2008_2025_qa.csv`
- `game_master_march_madness_2008_2025_year_coverage.csv`
- `build_game_model_ready.py`
- `game_model_ready_2008_2025.csv`
- `game_model_ready_2008_2025_qa.csv`

## Modeling Rules We Enforced
1. `random_state=27` wherever randomness is accepted.
2. 80/20 held-out test split.
3. No reporting training accuracy as final performance.
4. Grouped split by `YEAR + GAME_ID` to prevent mirrored-game leakage.

## Iteration History (Important)
- Early very high scores were traced to leakage risk when outcome-like fields were included.
- Leakage-safe numeric baseline landed around ~0.69 accuracy.
- Added opponent/differential features improved to ~0.73.
- CatBoost variant with leakage-safe filtering + categorical features reached:
  - Test Accuracy: **0.8949**
  - Test ROC-AUC: **0.9666**

## Presentable Model Artifacts
- Script: `run_catboost_variant1_presentable.py`
- Notebook: `catboost_variant1_presentable.ipynb`
- Metrics: `results_presentable_catboost_variant1.csv`
- Confusion matrix: `confusion_matrix_catboost_variant1.csv`
- Classification report: `classification_report_catboost_variant1.txt`
- Test predictions: `test_predictions_catboost_variant1.csv`
- Model file: `best_model_catboost_variant1.joblib`
- Metadata: `presentable_variant1_metadata.json`

## Leakage Audit and Certification
Global leakage audit files:
- `run_leakage_audit.py`
- `leakage_audit_results.csv`
- `leakage_audit_report.md`
- `leakage_audit_summary.json`

Variant-1 specific certification:
- `leakage_certificate_catboost_variant1.md`
- `leakage_certificate_catboost_variant1.json`

Certification result:
- **PASS**
- No score/round/target leakage tokens in features.
- No row overlap train vs test.
- No game-group overlap train vs test.

## Repro Commands (Resume Quickly)
Run presentable model:
- `python3 run_catboost_variant1_presentable.py`

Run leakage audit:
- `python3 run_leakage_audit.py`

Run leakage certificate for variant 1:
- (already generated this session; regenerate with same feature logic if pipeline changes)

## Known Caveats
- Extremely high performance in this domain can still come from subtle proxy leakage; always re-run leakage checks after any feature changes.
- Keep grouped split by `YEAR + GAME_ID` mandatory.

## Next Recommended Steps
1. Add year-based walk-forward validation (train through year t, test on t+1) for robustness.
2. Add probability calibration check (Brier score + calibration curve) for bracket probability use.
3. Freeze a final inference schema for future-year scoring inputs.
4. If adding new source columns, rerun:
   - `run_leakage_audit.py`
   - variant-1 leakage certificate checks

## Environment Notes
- Installed this session: `lightgbm`, `xgboost`, `catboost`.
