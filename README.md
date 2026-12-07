# CleanPolicy: Learning Sequential Data Cleaning Decisions with Deep Q-Networks

**CS 654 Reinforcement Learning, San Diego State University, Fall 2026 (Prof. Xin Zhang). Final project code, Group 10.**
Team: Anusha Karve, Atharva Pravin Hebare, Bhargav Shivbhakta, Mrudula Kulkarni, Vanshika Bohra.

Cleaning a table is rarely one step. You fill gaps, cap outliers, remove duplicates, and the order
you do it in changes the result. We treat that sequence of choices as a Markov decision process and
train reinforcement-learning agents to make it. Every policy is then graded on held-out test tables
against a hidden answer key that the agents never see.

## What is in this folder

| Item | Where |
|---|---|
| Source code (environment, agents, baselines, evaluation, experiments) | `cleanpolicy/` |
| **Trained models**: 38 per dataset (4 algorithms x 5 seeds, plus 6 reward ablations x 3 seeds). The 33 neural agents (DQN, Double DQN, Dueling DQN and the ablations) are NumPy `.npz` files; the 5 tabular Q-learning agents are `.json` Q-tables | `results/adult/models/`, `results/bc/models/` |
| Results: per-instance test results, summaries with 95% bootstrap CIs, learning curves, figures | `results/adult/`, `results/bc/` |
| **Example runs** of a trained agent, saved as text (no install needed to read them) | `sample_runs/` |
| **Demo** (optional): interactive page with a Technical details tab | `demo/index.html` |
| Automated tests (39) | `tests/` |
| Google Colab notebooks used for the full training runs | `CleanPolicy_Colab*.ipynb` |
| Scripts that rebuild the report tables and figures | `reporting/` |

## The RL problem at a glance

* **State (observation):** 19 numbers in [0, 1] summarising the current table (missing rates, rule violations,
  anomaly rates, duplicate rates, rows kept, cells changed, distribution shift, validation utility, last action,
  steps left, which action families were used, share of numeric columns). It never contains the true values.
* **Actions:** 13 = 12 cleaning operations (imputation, clipping, Isolation-Forest masking, typo and rule repair,
  exact and near de-duplication, dropping rule-violating rows) + STOP. Invalid actions are masked; each operation can be used at most twice.
* **Episode:** at most 6 steps, discount 0.99.
* **Reward (observable only):** `r = alpha*dQ + beta*dF1 - lambda*L - c` (quality gain, validation-F1 gain, over-cleaning penalty,
  step cost). Weights are chosen on validation data: Adult (2, 1, 4, 0.1), Breast Cancer (1, 1, 1, 0.1).
* **Agents (all in NumPy):** tabular Q-learning, DQN, Double DQN, Dueling DQN. Network 19-128-128-13, Adam, Huber loss,
  replay buffer 50k, target network synced every 200 steps, epsilon-greedy, **masked Bellman target** (max over valid next actions only).
* **Data:** UCI Adult (39,240 rows; 5 numeric + 8 categorical columns) and Wisconsin Breast Cancer (569 rows; 30 numeric).
  Splits are made **before** errors are injected; the test tables (Adult 58, Breast Cancer 42) are used once, for final results only.
* **Grading (hidden answer key):** repair score (numeric cell restored within 0.1 SD), error removed, false-modification rate,
  rows kept, duplicate recall, and the overall score J that combines them.

## Where each research question is answered

| Question | Command | Result file | Finding |
|---|---|---|---|
| RQ1: does a learned policy beat the best fixed cleaning sequence? | `python -m cleanpolicy verdict --dataset adult` | `results/<ds>/H1_verdict.json` (`cs654_rq1`) | Supported on Adult (DQN +0.093 repair, 95% CI [0.047, 0.140]; all 4 agents); not on Breast Cancer (DQN -0.008). See the note below the table. |
| RQ2: how does reward design shape the policy? | `train` + `evaluate` (ablations `dqn[no_q]`, `dqn[no_u]`, `dqn[no_l]`, `dqn[no_c]`, `dqn[util_only]`, `dqn[oracle]`) | `results/<ds>/E5_summary.csv` | Without the quality term the agent stops almost at once (0.4 steps); without the over-cleaning penalty it deletes rows (rows kept 0.906 Adult, 0.810 Breast Cancer). |
| RQ3: tabular Q vs DQN vs Double vs Dueling | `train`, `plots` | `results/<ds>/train_logs/`, `figures/` | On Adult the agents are within about 0.01 of each other (repair 0.529 to 0.539); learning curves level off by about 300 episodes. |
| RQ4: does it generalise to an unseen error rate and an unseen error mixture? | `evaluate` | `results/<ds>/E10b_severity.csv`, `E5_summary.csv` (`heldout_*`) | At the unseen 15% rate DQN scores 0.539 vs 0.536 at the training rates (Adult). The unseen mixture has only 2 instances, so no gap is claimed. |

**A note on the RQ1 comparator.** The "best fixed sequence" is the one sequence with the highest
validation J, found by exhaustive search to depth 2 and then beam search up to 6 steps. On Adult it
did not carry over well to the test tables. The hand-written pipeline, which is also a fixed sequence,
repairs more (0.564 vs 0.446 over all test tables). So DQN beats the searched sequence on repair, but it
does not beat the hand-written pipeline on repair (-0.025, table below). On the overall score J the
picture changes: DQN (0.608) is above the pipeline (0.577), the rule-based policy (0.590), the searched
sequence (0.517) and, narrowly, the greedy baseline (0.604). Only the condition-specific sequences, which
are picked per error type with the answer key, score higher (0.642). RQ1 holds as worded, but on Adult
the comparator proved weaker than careful hand design, and we report it that way.

**DQN vs the hand-written cleaning pipeline (all test tables; seeds averaged per table, then paired by table, 95% bootstrap CI):**

| Metric | Adult: DQN vs pipeline | Breast Cancer: DQN vs pipeline |
|---|---|---|
| Overall score J | 0.608 vs 0.577 (+0.031 [0.016, 0.048]) | 0.562 vs 0.389 (+0.173 [0.132, 0.223]) |
| Repair score | 0.539 vs 0.564 (-0.025 [-0.032, -0.018]) | 0.097 vs 0.073 (+0.024 [0.015, 0.034]) |
| Error removed | 0.646 vs 0.678 (-0.031) | 0.505 vs 0.441 (+0.064 [0.046, 0.081]) |
| Correct values changed | 0.005 vs 0.008 | 0.012 vs 0.007 |
| Duplicates removed | 0.606 vs 0.368 (+0.238 [0.176, 0.299]) | 0.874 vs 0.345 (+0.530) |

In short, the agent beats the hand-written pipeline on overall score on both datasets. On Adult the
pipeline still repairs slightly more cells; the agent wins by changing fewer correct values and catching
far more duplicates. The gap is much wider on Breast Cancer. That dataset is smaller and also all-numeric,
so we cannot say which of the two explains it.
The agent is not ahead of every simple baseline, though. A greedy one-step lookahead is statistically tied with
it on Adult overall score (+0.004, 95% CI [-0.016, 0.036]), and a rule-based policy matches its repair score on
Adult and repairs slightly more on Breast Cancer (0.108 vs 0.097).

## Quick start: see a trained agent work (about 2 minutes)

```bash
pip install -r requirements.txt
python -m pytest -q                       # 39 tests
python -m cleanpolicy demo --dataset bc --model results/bc/models/dqn__main__seed0.npz --condition mixed_spike_missing --severity 0.15
```
This loads the trained DQN and cleans one held-out Breast Cancer table, step by step. For each step it
prints what the agent sees, its top three Q-values, the reward and what the action changed. The last
line is the true result, taken from the answer key.
The same output is saved in `sample_runs/bc_dqn_spikes_missing_15pct.txt` (a second run, on near duplicates, is in
`sample_runs/bc_dqn_near_duplicates_15pct.txt`). Breast Cancer ships with scikit-learn, so this needs no download.
Adult is downloaded from UCI on first use (see Install below).

## Demo (optional)
* `demo/index.html`: double-click to open it in any browser; it works offline. The **Technical details** tab
  collects the MDP, hyperparameters, metrics and all result tables on one page. In the demo itself you can play the table yourself, watch the
  trained DQN (seed 0) clean the same held-out table with its rewards and Q-values, then switch on the X-ray to
  compare you, the agent, the hand pipeline and the best sequence found with the answer key. "Change the dirt" switches
  between six error types, including a mixture never seen in training. Every outcome on the page was computed by the real
  environment and trained model; `python demo/export_demo.py results demo/data.js` regenerates it.

---

# Technical reference

## 1. Install (once)

Tested with **Python 3.13** and the versions pinned in `requirements.txt` (NumPy 2.4, pandas 2.2, scikit-learn 1.6). It also ran unchanged with NumPy 2.5 and pandas 3.0. No GPU and no deep-learning framework needed: DQN is written in NumPy.
Works on Windows, macOS and Linux.

### Option A: Anaconda (recommended if you have it)
Open **Anaconda Prompt** (Windows) or a terminal (macOS/Linux), go to the project folder, then:
```bash
cd path/to/rl-data-cleaning-agent
conda env create -f environment.yml     # creates an environment called "cleanpolicy"
conda activate cleanpolicy
```
Every time you come back later, just run `conda activate cleanpolicy` first.
Use this terminal, not Jupyter: the project runs from the command line.

### Option B: plain Python
```bash
cd path/to/rl-data-cleaning-agent
python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. Check that everything works (about 1 minute)

```bash
python -m pytest -q                  # 39 tests: leakage, corruption, actions, masks, DQN maths
python -m cleanpolicy gates          # toy task: every agent must reach 3.00 / 3.00
```

## 3. Run the project

### Quick run: use this first (about 7 min for bc and 17 min for adult on a 2-core laptop)
```bash
python -m cleanpolicy all --dataset bc    --mode quick --jobs 2
python -m cleanpolicy all --dataset adult --mode quick --jobs 2
```
Quick mode uses few episodes and seeds. Its numbers are only a smoke test, so **do not report them.**

### Full run (the results you report)
```bash
python -m cleanpolicy all --dataset bc    --jobs 4
python -m cleanpolicy all --dataset adult --jobs 4
```
* `--jobs N` trains N agents in parallel. Use about the number of CPU cores you have.
* The full run trains 4 algorithms x 5 seeds plus 6 reward ablations x 3 seeds = 38 agents per
  dataset (800 episodes each). Expect several hours per dataset on a laptop; leave it running
  overnight. You can lower the cost with `--episodes 400` or `--seeds 0 1 2`.
* **Adult** is downloaded automatically from UCI the first time. If your network blocks it,
  download `adult.data` and `adult.test` from https://archive.ics.uci.edu/dataset/2/adult
  and put both files in `data/raw/adult/`.
* **Breast Cancer** ships with scikit-learn; nothing to download.


### If a run stops (power cut, sleep, Colab disconnect)
Just run **the same command again**. Progress is saved as it goes:
* each trained agent is saved when it finishes, and agents already trained with the same settings are skipped;
* the sequence search is reused if it finished with the same settings;
* every finished test instance in `evaluate` is saved in `results/<dataset>/eval_checkpoint/` and skipped.
Changing the settings (for example `--episodes`) automatically redoes the affected work.

### Google Colab
Open `CleanPolicy_Colab_BC.ipynb` and `CleanPolicy_Colab_Adult.ipynb` in two Colab tabs (one dataset each, in parallel), or `CleanPolicy_Colab.ipynb` for both in one tab, and run the cells top to bottom. It keeps the project and all
results in your Google Drive (`MyDrive/CleanPolicy`), so a disconnect loses nothing.

### Run one stage at a time
Every stage reads what earlier stages wrote, so you can re-run one without redoing the others:
```bash
python -m cleanpolicy order    --dataset adult   # E6
python -m cleanpolicy search   --dataset adult   # best fixed / condition-specific sequences
python -m cleanpolicy weights  --dataset adult --jobs 4   # choose reward weights on validation data
python -m cleanpolicy train    --dataset adult --jobs 4   # E7, E8, E9
python -m cleanpolicy evaluate --dataset adult   # E3, E4, E5, E10, E15
python -m cleanpolicy plots    --dataset adult   # all charts
```

### Demo for the presentations
Cleans one held-out dataset step by step and shows what the agent sees, its top choices
(Q-values), what each action changed, and the true result from the answer key:
```bash
python -m cleanpolicy demo --dataset adult --model results/adult/models/dqn__main__seed0.npz
python -m cleanpolicy demo --dataset adult --model results/adult/models/dqn__main__seed0.npz --condition mixed_spike_missing --severity 0.2
```
The rewards printed by the demo use the weights in `<out-dir>/<dataset>/reward_weights.json`, so keep
`--out-dir` pointing at the results folder of the trained model (default `results`). The sample run in the
final report is
`python -m cleanpolicy demo --dataset bc --model results/bc/models/dqn__main__seed0.npz --condition mixed_spike_missing --severity 0.15`.

### Transfer to a dataset with real errors (E11, advanced)
Any benchmark given as `dirty.csv` + `clean.csv` (e.g. *Hospital* from the Raha/Baran repository):
```bash
python -m cleanpolicy transfer --dirty path/to/dirty.csv --clean path/to/clean.csv \
       --model results/adult/models/dqn__main__seed0.npz
```

## 4. Where the results go

Everything is written to `results/<dataset>/`:

| File | Contents |
|---|---|
| `E6_order_sensitivity.csv`, `E6_order_summary.csv` | E6 does cleaning order matter? (the summary is the range over all 24 orderings) |
| `E6_order_within_set.csv` | E6 range among orderings that executed the same operations; written by `reporting/e6_within_set.py` |
| `search_sequences.json` | best fixed / condition-specific sequences chosen on validation |
| `E0_weight_selection.csv`, `reward_weights.json` | reward-weight candidates scored on validation, and the weights chosen |
| `train_logs/*.json`, `models/*` | E7 learning curves, TD loss, Q-values; trained models |
| `E5_test_results.csv` | every method x every held-out test instance (E3, E4, E5, E10), with data quality before and after cleaning |
| `E10b_severity.csv` | repair score, error reduction, damage and J by error rate (5/10/15/20%) |
| `E5_summary.csv` | means with 95% bootstrap confidence intervals. For the RL methods each (table, seed) run is one row (n = tables x 5 seeds), so these intervals are too narrow; the paired comparisons in this README average seeds per table first |
| `E5_downstream.csv` | logistic regression / random forest accuracy after cleaning |
| `E15_headroom.csv`, `E15_headroom_summary.csv` | adaptivity headroom |
| `H1_verdict.json` | hypothesis tests from the saved results; the `cs654_rq1` entry is RQ1 (each learned method vs the searched best fixed sequence); recompute with `python -m cleanpolicy verdict --dataset adult` |
| `figures/*.png` | all charts (200 dpi) |
| `manifest.json` | dataset checksums, split sizes, configuration |

## 5. What is in the code

```
cleanpolicy/
  datasets.py      loaders (Adult, Breast Cancer, dirty/clean pairs), fixed 60/20/20 splits
  schema.py        column roles and domain knowledge (ranges, vocabularies, linked fields)
  quality/rules.py rule registry (range, domain, cross-field), used by the environment and evaluator
  quality/dimensions.py observable data-quality dimensions of a table
  corruption.py    corruption lab + hidden answer key
  evaluator.py     the ONLY code that reads the answer key; repair score etc.
  actions.py       the 13 frozen cleaning actions (IDs 0-12)
  env.py           the MDP: 19-feature observation, masks, reward variants
  agents/dqn.py    DQN / Double DQN / Dueling DQN in NumPy
  agents/tabular.py tabular Q-learning
  baselines.py     no cleaning, random, fixed, rule-based, greedy, sequence search, oracle
  experiments.py   experiment stages (order, search, weights, train, evaluate)
  plots.py         charts
  toy.py           toy task for the learning-code gate
tests/             39 tests (+ a generator for an Adult-format test file)
```

### Frozen contracts (do not change without recording it)

**Actions (13):** 0 median impute, 1 KNN impute, 2 mode impute, 3 group-wise impute,
4 clip 3xIQR, 5 clip 1.5xIQR (code columns such as education-num are never clipped; mostly-zero
columns such as capital-gain/loss keep their zeros and get bounds from their non-zero values), 6 Isolation Forest flags set to missing, 7 fix typos,
8 linked-field rule repair, 9 exact dedup, 10 near dedup, 11 drop rule-violating rows, 12 STOP.
Masked when nothing to act on, not applicable, or already used twice.

**Observation (19, all in [0,1], no ground truth):** missing_num, missing_cat, range_viol,
domain_viol, cross_viol, anomaly_rate, iforest_rate, exact_dup, near_dup (these nine are
multiplied by 4 then clipped so small defect rates are visible), rows_kept, cells_changed,
dist_shift, val_utility, last_action, steps_left, used_impute, used_outlier, used_dedup,
numeric_frac.

**Main reward (observable):** `r = w_q*dQ + w_u*dU - w_l*L - w_c*C`

**Weights are chosen on validation data** (`weights` stage, run automatically before `train`):
each candidate in `weight_grid` (config.py) trains one short DQN run (seed 99, not a reported seed),
the greedy policy is scored by mean J on the validation instances, and the best candidate is fixed
for every training run. The test pool is never used. Changing the grid redoes the selection and
retrains the agents.

* `dQ` change in proxy quality (missing, range, domain, cross-field, duplicates), scaled by the starting defect level
* `dU` change in validation macro-F1 of a logistic regression trained on the current data and scored on a
  **trusted clean validation sample** (assumption stated, as in ReClean), scaled by 0.05 and clipped to [-1, 1]
* `L` over-cleaning penalty: changes to cells that **looked clean** (not out of range, not |z|>3,
  not out of vocabulary, not a broken linked pair) + rows dropped for reasons other than
  duplication + distribution shift. Fixing an obviously wrong value is not penalised.
* `C` one per step

**Oracle reward** (`dqn[oracle]`) uses the hidden truth. It is a **privileged diagnostic reference only**,
never the main policy and never part of the fair comparison.

**Masking:** invalid actions are excluded both when acting and in the Bellman target
(`max over valid a'`); unit-tested in `test_masked_bellman_target_ignores_invalid_actions`.

**Primary metric:** repair score = mean of T_num (corrupted numeric cells restored within
0.1 training SD) and A_cat (exact match on corrupted categorical cells); deleted rows count as
not repaired.

**Error reduction (added after the first runs):** the strict 0.1-SD tolerance means an imputed
or clipped value almost never counts as "repaired", so the repair score is small for every
method. `error_reduction` = share of the numeric damage undone on corrupted cells
(errors capped at 3 SD; a missing or deleted value counts as 3 SD). It is reported next to the
repair score, which stays the primary metric.

**Objective J** (used to pick sequences with the answer key, and by the oracle ablation):
`J = mean(error_reduction, A_cat, dup_recall over the components present) - 2*false_mod_rate - lost_rows`.

Also reported: MAE/RMSE (in SD units), false-modification rate, retention, duplicate
precision/recall, steps, runtime, and observable data quality after cleaning (five DQ dimensions
and residual defects: missing cells, rule violations and duplicate rows per row).

**Leakage rules:** exact duplicates removed and splits fixed **before** corruption; the target is
never corrupted, observed, or edited; only `evaluator.py` (and the oracle ablation) reads the
answer key; validation is used for tuning, test only for final results.
Training tables use training rows only and test tables use test rows only. The validation split is cut into two
disjoint halves: `val_probe` (the clean sample behind the reward's validation F1) and `val_tune`
(the tables used to choose reward weights and fixed sequences), so tuning never scores a model on
clean copies of the rows being cleaned. All of this is unit-tested.

## 6. Notes and honest limitations
* Breast Cancer has no real defects; all its errors are synthetic (stated in the manifest).
* Adult rows with native missing values ("?") are removed to build the
  clean reference used for controlled corruption. `fnlwgt` is a sampling weight and is not a
  cleaning feature.
* Gaussian noise of 1 SD is largely not recoverable by any action; it is kept on purpose so
  every method is penalised fairly for non-identifiable errors.
* The 19-feature observation summarises the table, so the problem is only partly Markov. The previous
  action enters it as a single scaled index (feature 13), not one-hot.
* The test pool uses two instance seeds (100 and 101), so the unseen error mixture has only 2 test
  tables per dataset. RQ4 is answered for the unseen 15% error rate; for unseen error combinations it
  is not answered conclusively.
* The Dueling head subtracts the mean advantage over all 13 actions, including masked ones (the
  standard formulation); masking is applied afterwards, when acting and in the target.
* `tests/make_adult_fixture.py` writes a **synthetic** file in the Adult format used only for
  tests. Never report numbers from it.
* Not built (outside the scope of this project): a Streamlit app, a PPO/A3C comparison and a
  25-feature observation ablation.

## Report tables
The scripts in `reporting/` rebuild every number, table and figure in the final report from a
results folder, and list any number in a LaTeX file that does not appear in the results:
```bash
python reporting/report_numbers.py results numbers.json
python reporting/make_tables.py numbers.json tables.tex
python reporting/report_figures.py results figures
python reporting/e6_within_set.py results
python reporting/crosscheck.py report.tex numbers.json
```
