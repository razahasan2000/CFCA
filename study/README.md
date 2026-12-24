# Temporal, hydraulic and input alteration studies

Run inside study/ under the base CFCA checkout (see the archive README). Use a clean Python 3.12 environment on Linux x86-64. Input files in ../data/ are unchanged. All scripts are local except extract.py, which retrieves the official source archive if hydraulic.zip is absent. Existing CSV results will be overwritten on regeneration. Store a copy for comparison. To check existing results without refitting, run only summarize.py and verify.py after installing dependencies.

    python -m pip install -r requirements.txt
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python time_eval.py
    python extract.py
    python rig.py
    python recurrence.py
    python faults.py
    python summarize.py
    python verify.py

The included cycles.csv can be used directly in place of extract.py. It contains four condition settings, one stability flag and summary statistics for 14 physical channels. Source: N. Helwig, E. Pignanelli and A. Schütze, Condition monitoring of hydraulic systems, UCI, https://doi.org/10.24432/C5CW21 (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). Transformation: each cycle becomes four summaries per physical channel. The complete supplementary ZIP includes hydraulic.zip. In this checkout, extract.py downloads it if needed.

## Outputs

- folds.csv reports all evaluations. end is the zero-based start of the future 200-row block. k=999 means all retained columns and h is the zero-based hyperparameter choice. The prior uses no features. The tuning objective is AP with ties favouring the first candidate. The sigmoid calibrator uses the same historical validation block as selection. It never uses the future block. Elastic-net logistic regression uses equal L1/L2 mixing, balanced loss and nonnegative split coefficients with L-BFGS-B. Final solver convergence is asserted. probabilities.csv contains future-row predictions. drift.csv describes marginal input shifts, without a causal diagnosis. time_summary.csv is Table 8. periods.png is Figure 5.
- rig.csv and rig_summary.csv report held-out component prediction. recurrence.csv gives the two unused profile subsets' sensor counts for the original screen within each fold. Sensors are grouped by channel name. replacement.csv contains triplets and held-out effects. reliance.csv averages task-fold means. Conditional permutation uses nearby records as an approximation. No sensor ID is a known physical fault label here.
- faults.csv records all methods on the same 280 altered batches. Source feature identifiers are one-based. second=-1 means a single target. changed counts altered rows. tv is mean total variation of class probabilities. flips is the fraction of changed hard labels. rr is reciprocal rank. shift compares the altered batch mean to the training mean, in training SDs. paired compares SHAP outputs on the same rows before and after alteration. input uses the same paired information directly. Neither paired method represents unpaired deployment. The cfca variant fixes the review budget at three after global exclusion. Summary outputs are localization.csv and fault_modes.csv.
- contrasts.csv compares recall against budgeted CFCA, averaging the seven modes within each seed before pairing. Positive effects favour the comparator. Intervals use 10,000 seed-block draws and are not simultaneous. Holm controls multiplicity across the 16 exploratory tests. Repeated subsets and the same sites limit external generalisation.
