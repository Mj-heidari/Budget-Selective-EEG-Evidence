# Budget-Selective EEG Evidence

Reliability-guided conditional GAN augmentation and a selective evidence-budget
policy for release-blocked pediatric EEG decoding.

**Observed operating point.** On 514 children and adolescents from HBN-EEG releases R4,
R5, R7 and R9, an inner-tuned policy answers for 84% of held-out children
with balanced accuracy 0.739 using 24.2 s of clean data per condition. A fixed
40 s protocol achieves 0.720 on **all** children; these accuracy figures are
from different populations and must not be interpreted as a paired gain. A
stricter policy reaches 0.827 on the 48% it accepts most confidently. Acquisition batch
dominates every modelling choice: held-out accuracy spans 0.638 to 0.785 across
the four releases, roughly six times the largest modelling effect.

## Windows quick start

Install 64-bit Python 3.12 and Git. Open a PowerShell terminal:

```powershell
git clone https://github.com/Mj-heidari/Budget-Selective-EEG-Evidence.git
cd Budget-Selective-EEG-Evidence
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[bdf]"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m hbn_r3.cli demo --output demo_data/features.csv
.\.venv\Scripts\python.exe -m hbn_r3.cli run --features demo_data/features.csv --config configs/smoke.json --output outputs/smoke
```

Use a new output folder on every run. The data and preparation requirements
are summarised below; inspect `--help` for each preparation command.

## Your data

Default root: `D:\EEG_Dataset\HBN_100Hz`.

Folders: `R4_L100_bdf`, `R5_L100_bdf`, `R7_L100_bdf`, `R9_L100_bdf`. These
normalize to internal release names without `_bdf`. Sampling frequency comes
from file metadata.

The folder names do not reveal diagnosis labels, EEG channel mapping, condition
event codes or cleaning history. Supply verified labels and family IDs, EEG-only
channel names, six scalp regions, and EO/EC intervals. Schema-only examples
intentionally contain no guessed participant data or event times.

```powershell
.\.venv\Scripts\python.exe -m hbn_r3.cli inspect-data --root "D:\EEG_Dataset\HBN_100Hz" --output local/inventory.csv
```

Review the input contract and BDF preparation steps below. Keep recordings,
local manifests, and experiment outputs outside git; `local/`, `outputs/`, and
recording formats are ignored.

## Reproducing the study

The reported study decodes age band — the median split of the cohort at 10.0
years — from the same participants and the same 315 measurements throughout.
A decodable target is required: a coverage–accuracy curve computed on a
chance-level classifier measures nothing. Build the label from the feature
table, then run the three studies and the policy-target sweep:

```powershell
.\.venv\Scripts\python.exe -m hbn_r3.cli run --features local\features_ageband.csv --config configs\gan_research.json    --output outputs\augmentation
.\.venv\Scripts\python.exe -m hbn_r3.cli run --features local\features_ageband.csv --config configs\budget_research.json --output outputs\budget
.\.venv\Scripts\python.exe -m hbn_r3.cli run --features local\features_ageband.csv --config configs\research.json        --output outputs\classifiers
.\.venv\Scripts\python.exe -m hbn_r3.cli run --features local\features_ageband.csv --config configs\budget_t35.json      --output outputs\budget_t35
```

Repeat the last line for `budget_t30`, `budget_t25` and `budget_t20`, then
render the figures:

```powershell
.\.venv\Scripts\python.exe scripts\make_figures.py outputs outputs\figures
```

## Methods

- 315 spectral, phase-lag connectivity, strength and EO/EC contrast candidates.
- Real-training-only imputation, optional demographic adjustment,
  reliability/release selection and scaling.
- Random forest, RBF-SVM and regularized logistic regression.
- Conditional least-squares GAN implemented in NumPy; no PyTorch or GPU needed.
- Duplication, Gaussian jitter, unguided GAN, support-filtered GAN and
  reliability-guided GAN comparisons, with the augmentation ratio tuned on
  inner folds and allowed to be zero.
- Nested clean-data budgets of 20 and 40 seconds per condition; margin-only
  versus full/half-view agreement policies.
- Real inner-validation policy fitting; abstention if the selected policy
  cannot meet the prespecified development target.
- Participant-blocked release holdout, saved outer models, split records,
  augmentation diagnostics and paired comparisons.

A selective-performance target is a development constraint, not a guaranteed
real-data accuracy. Always report coverage and fixed-budget performance
alongside selective results. These budgets are retrospective clean-data use,
not prospective acquisition times. Generated vectors are not raw EEG and are
not privacy-certified. No family identifiers are distributed with these
releases, so blocking is participant-level and residual sibling dependence is
disclosed rather than assumed away.

## Configurations

| File | Purpose |
|---|---|
| `smoke.json` | Short synthetic exercise of nine classifier/augmentation variants |
| `research.json` | Primary classifier and selection comparisons |
| `research_adjusted.json` | Age/age-squared/sex residualization sensitivity |
| `gan_research.json` | Matched augmentation comparisons; ratio includes zero |
| `budget_smoke.json` | Small synthetic policy check |
| `budget_research.json` | Real-data budget/abstention experiment |
| `budget_t35.json` … `budget_t20.json` | Policy-target sweep, accepted-accuracy targets 0.65 to 0.80 |

`research.json` includes a `demographics` model. For an age-band target it
reaches 0.994 because age is one of its inputs; the number measures the leak,
not the model, and it is excluded from the reported comparison.



## Data and validation contract

An input participant NPZ contains `eo` and `ec` arrays of nonoverlapping clean
4 s epochs in volts, with shape `(epochs, channels, 400)`, `sfreq=100`, unique
`ch_names`, `units="V"`, and an audited `cleaned` flag. Preserve the order of
epochs and the verified EO/EC event boundaries. A manifest records unique
participant ID, release, NPZ path, binary label, age, sex, grouping ID,
preprocessing provenance and a reviewed label source. Four releases are
required; release labels are curation tranches, not independently recruited
clinical sites. If family IDs are missing, participant grouping leaves sibling
correlation unresolved. A six-region channel map must use checked sensor
coordinates; supplied examples are templates and are not an anatomical
certification. Do not guess EO/EC triggers or merge unrelated short fragments.

For BDF preparation, inventory with `inspect-data`, check representative files
from all four releases with `inspect-bdf`, verify stimulus/annotation codes,
and create reviewed channel and interval manifests. Use `prepare-cohort` with
explicit filtering and reference policy, then inspect rejection logs and
representative traces before `validate-data` and `extract`. Four-second epochs
are formed inside verified condition blocks with 2 s boundary trimming.
Artifact rejection and BAD annotations determine eligible epochs. The
released 20/40 s subsets use nested 5/10-epoch selections from a fixed
15-epoch anchor distributed over the available clean recording; these are **clean-data subsets assembled retrospectively**,
not the first 20 or 40 chronological seconds of a session. The half views at
20 s contain only 2 clean epochs per condition each, and at 40 s contain 5
each, when the configured clean-data requirement is met. Two epochs yield
unstable phase-lag estimates; this limits split-view agreement at 20 s. There is no prospective
per-epoch stopping experiment here. Preprocessing at 100 Hz cannot undo aliasing
introduced before the supplied BDF derivative.

The main budget configuration fixes `K=20` selected features and release
penalty `lambda=1` (RF depth 10 and minimum leaf 5). This was a computationally
restricted design choice: the budget study did **not** tune K or lambda. The
separate classifier configuration considers K in {20, 40}, lambda in {0.5,
1.0}, leaf in {2, 5} and depth in {10, unrestricted}, selecting inner mean BA
with the first grid entry breaking ties. Do not cite that broader search as
tuning performed within the budget experiment. The saved `inner_tuning.csv`
records the actual candidate scores; `features_{release}_{model}.csv` reports
the selected feature count per outer fit. If scores have fewer than K usable
features the implementation selects the available number.

The policy confidence is `|margin|` or, for split agreement, the smallest
absolute margin among full and two half views when all three signs agree;
otherwise it is zero. For each q in {0, 0.25, 0.5, 0.7, 0.85, 0.95}, compute
separate empirical confidence quantiles for 20 s and 40 s using **real inner
out-of-fold predictions**. Check in order 20 s, 40 s; accept when confidence
is strictly greater than the relevant threshold, otherwise abstain at 40 s.
A feasible q has inner accepted accuracy and accepted BA both at least
`1 - target_error`, coverage at least `min_coverage`, and at least five
accepted examples from each class. Among feasible q, minimize mean clean
seconds, then maximize coverage; candidate order resolves further ties.
No feasible q means abstention for the entire held-out release. These are
empirical development constraints, not formal risk or conformal guarantees.
The same inner folds also choose model hyperparameters, which can make the
policy selection statistics optimistic, although test releases are untouched.

## Audit saved predictions

```powershell
.\.venv\Scripts\python.exe scripts\audit_existing_budget.py outputs\budget_t30 --model proposed_guided --out outputs\budget_t30\audit.json
```

Run the same command for the other target folders, including the selected
0.70 target. `--features local\features_ageband.csv` additionally reports
age quartiles, observations close to age 10 and sex strata. The audit joins
`budget_predictions.csv` and `oof_predictions.csv` by participant, checks
labels/release/group integrity and reports the fixed 40 s accuracy and BA
on *exactly the accepted participants*, including a paired group-bootstrap
interval for selective-minus-fixed BA and accuracy. Each release has its own
coverage and accepted-case comparison. The pooled fixed-40 BA over everyone
is also provided, but is a different estimand. No new numbers should enter a
revised paper until the original held-out files have been audited.

Without those files, the reported 0.739 versus 0.720 is descriptive only. Even
with the files, a participant bootstrap conditional on four fitted models
does not show transfer uncertainty across new acquisition batches. Four held-out
releases limit claims about release-generalizable risk. The policy's target
levels cannot be called calibrated probabilities: RF decision margins are
`predict_proba - 0.5`, and the repository does not fit isotonic or conformal
calibration. A strong follow-up should compare a plain margin policy at
matched coverage, report risk versus coverage per release, and evaluate any
new calibration or ComBat-style harmonization strictly within training
releases (including behavior on unseen release labels). Multiple RF/GAN seeds
and novel 20/40 s epochs or intermediate budgets require new fitting or
feature extraction; no result is claimed for them here.

## Related methods and scope

Selective classification under distribution shift studies coverage and error
when the evaluation distribution changes; R3-Budget combines a reject option
with an extra clean-data budget and explicit held-out-release evaluation.
This is a specific empirical protocol, not a new risk guarantee. EEG feature
harmonization with ComBat has been investigated for multisite resting EEG, but
this repository has not run that baseline and an unseen-release ComBat mapping
needs an explicit deployment assumption. See [Selective Classification Under
Distribution Shifts](https://pubmed.ncbi.nlm.nih.gov/41019465/), [ComBat models
for harmonization of resting-state EEG features in multisite studies](https://pubmed.ncbi.nlm.nih.gov/39369552/)
and [Conformal Risk Control](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html).

A held-out coverage-versus-error plot can be regenerated from completed target
sweep folders without model fitting. Points at zero coverage have undefined
accepted-case error and are omitted from the curve (but retained in the CSV).

```powershell
.\.venv\Scripts\python.exe scripts\plot_budget_curves.py outputs\budget_t20 outputs\budget_t25 outputs\budget_t30 outputs\budget_t35 --out outputs\budget_curves.png
```

The plot displays each release and the pooled cohort separately; an apparent
pooled trend may mask a release-specific failure.
