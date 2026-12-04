# Selective EEG evidence budgets

Research implementation of release-blocked evaluation for pediatric resting-state EEG. The pipeline derives regional spectra and connectivity from verified eyes-open and eyes-closed epochs, scores feature reliability across training releases, fits classifiers, and compares selective policies at nested clean-data budgets. This is retrospective evidence selection, not a prospective acquisition controller or clinical screening system.

## Repository contents

| Path | Role |
|---|---|
| `src/hbn_r3/bdf.py` and `data.py` | BDF inspection, verified condition intervals, epoch preparation, and cohort validation |
| `src/hbn_r3/features.py` | Regional spectral and phase-lag features and nested clean-epoch subsets |
| `src/hbn_r3/model.py` | Training-only imputation, reliability/release feature selection, scaling, and classifiers |
| `src/hbn_r3/augmentation.py` and `gan.py` | Matched augmentation alternatives and conditional synthetic-feature generator |
| `src/hbn_r3/budget.py` | Margin and split-view agreement policies with empirical threshold selection |
| `src/hbn_r3/evaluation.py` | Held-out-release evaluation, tuning, and saved predictions |
| `scripts/audit_existing_budget.py` | Matched accepted-cohort comparisons and release/subgroup summaries from saved outputs |
| `scripts/plot_budget_curves.py` | Held-out coverage versus accepted error from saved policy sweeps |
| `configs/` | Study configurations and recorded search grids |
| `tests/` | Data-contract, policy, and reporting checks |

The budget study uses 20 and 40 clean seconds **per condition**, represented by five and ten four-second epochs drawn from a fixed 15-epoch anchor across an already-cleaned recording. The two disjoint half-views at the shorter budget contain only two epochs per condition each. These budgets do not measure chronological time from session start. Cohort-derived transformations and policy thresholds are fitted within training releases only; each outer fold holds out a release tranche. Release labels are not interchangeable with independent sites.

The main budget configuration fixes 20 selected features and a release penalty of 1.0; a separate classifier comparison considers a wider grid. The policy compares full-margin and split-view agreement signals. An inner out-of-fold confidence quantile supplies a threshold for each budget. It accepts at the first qualifying budget and otherwise abstains. Development accuracy targets are empirical feasibility criteria, not calibrated risk guarantees. Selective accuracy must be compared with a fixed-budget predictor on the *same accepted participants*; coverage and results for each held-out release are separate quantities.

## Evaluation scope

The age-band endpoint is demographic and does not provide diagnostic validation. Family identifiers are not distributed in the described releases; unresolved relatedness and cohort composition may affect transfer estimates. Optional augmentation is evaluated in feature space and is not a raw-EEG physiological model. The repository excludes participant data, generated features, saved predictions, trained models, and manuscript material. No formal error guarantee, unseen-release harmonisation estimate, or real-time processing benchmark is provided.
