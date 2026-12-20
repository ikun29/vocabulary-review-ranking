# Vocabulary review ranking under daily budgets

This archive compares within-day ranking policies under a common interval scheduler. Outcomes are simulated expected retained items. No individual learning records are included.

## Public verification
Run `python verify.py` with Python 3.12, without optimization. The script checks file hashes, counts the table entries and recomputes worst-case regret for 16 policies in two cohorts under 9 and 12 environments. It does not refit models or independently validate all table entries.

- policies.csv gives paired means relative to earliest due. Columns are response model / endpoint model. P_cal denotes calibrated power, L count half-life, M_S interval-aware and E_cal calibrated exponential. Regret is the largest within-environment gap to the best policy.
- regret_intervals.csv contains learner-bootstrap percentile limits for paired regret differences, 10,000 draws.
- table_cells.csv maps aggregate values to Tables IV–X in the Chinese review manuscript. Indices start at one, excluding headers. Source values are separated by vertical bars. The last column records the original display check.
- validation.csv gives held-out Brier scores by interval in days. Diff is MS minus Pdef. Columns prefixed user weight learners equally. The 8-13 and 14+ strata are omitted to avoid isolating a small subgroup for both cohorts. Overlapping intervals must not be summed.

## Restricted rerun
Historical application data are not distributed. The separate MaiMemo release is at https://huggingface.co/datasets/Maimemo/maimemo-algorithm-experiment-01 . Full reruns require authorized copies of snapshot.json, research-history.ndjson and maimemo_fsr.tsv in inputs/. Never commit inputs or generated participant-level outputs.
Use Node 26, npm install, Python 3.12 and pip install -r requirements.txt. Run in order:

1. node v2_rev/step1_prep_and_audit.cjs
2. python v2_rev/step2_fit_models.py
3. node v2_rev/step3_run_simulations.cjs
4. node v3_algo/run_algo_experiments.cjs
5. node v3_algo/run_norm_consensus.cjs
6. python v3_algo/analyze_algo_results.py
7. python v2_rev/step4_analyze_all.py

The public scripts use portable paths, the npm package instead of the vendored build and sorted worker output. The archived estimates used the frozen study row order. Finite bootstrap interval endpoints may differ under reordering. The portable restricted pipeline has not been rerun here. Aggregate verification does not require the restricted data.

## Licensing
Code is MIT licensed. Aggregate results under results/ are CC BY 4.0.
Third-party software and original datasets retain their own licenses.
## Release scope
This repository supports the paper on response models, endpoint scoring and review counts under daily budgets.
It contains experimental analysis code and cohort aggregates. It does not contain the complete vocabulary application.
The archive supports aggregate checks. It cannot reproduce private-data fitting without authorized source records.
