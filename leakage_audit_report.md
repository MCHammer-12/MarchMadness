# Leakage Audit Report

- Dataset: `game_model_ready_2008_2025.csv`
- Split: grouped 80/20 by `YEAR + GAME_ID`, `random_state=27`

## Results

```text
            scenario  test_accuracy  test_f1  test_roc_auc  n_features
          score_only       1.000000 1.000000      1.000000           3
          round_only       1.000000 1.000000      1.000000          10
with_score_and_round       0.985981 0.985981      0.999367         739
          with_round       0.953271 0.953704      0.993406         736
          with_score       0.700935 0.703704      0.758276         727
       baseline_safe       0.689252 0.692841      0.756900         711
```

## Conclusion

- Baseline leakage-safe accuracy: **0.6893**
- With score columns: **0.7009** (lift +0.0117)
- With round columns: **0.9533** (lift +0.2640)
- With score + round columns: **0.9860** (lift +0.2967)

Large positive lifts from score/round indicate these fields leak post-outcome information for pre-game prediction.