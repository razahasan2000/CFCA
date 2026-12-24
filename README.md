# CFCA | When stable rankings miss conditional features

This replication evaluates Consistent Feature Contribution Aggregation as a descriptive screen for model behaviour. Global importance is standard mean absolute TreeSHAP. A flagged feature is a candidate for inspection. The results do not establish safety, causality or a controlled false discovery rate.

## Expanded study

The expanded analysis includes **[extension/](extension/)** and **[study/](study/)**. These directories are already in this checkout. The archive extraction instructions in their original READMEs apply only if you start from the [earlier replication](https://github.com/razahasan2000/CFCA/tree/982499651a26778d00ea9c9b95c5dc63b004dfaa). The earlier experiments below remain part of the study.

| Manuscript | Evidence | Code and results |
|---|---|---|
| Sections 3–6 | Initial refits and simulation | Root-level scripts and JSON files described below |
| Sections 7–8 and Appendix B | 480 simulation fits and SECOM reconstruction diagnostics | [Protocol](extension/README.md) · [Conditions](extension/conditions.csv) · [Residuals](extension/residuals.csv) |
| Section 9 | Five future SECOM periods, two histories and eight configurations including the prior | [Fold scores](study/folds.csv) · [Predictions](study/probabilities.csv) · [Shift diagnostics](study/drift.csv) |
| Section 10 | Hydraulic test rig, 2,205 cycles and 144 grouped condition profiles | [Performance](study/rig_summary.csv) · [Recurrence](study/recurrence.csv) · [Replacement](study/replacement.csv) |
| Section 11 | Seven controlled input changes across 280 batches | [Localisation](study/localization.csv) · [Paired contrasts](study/contrasts.csv) |

### Check supplied results

Use Python 3.12 on Linux x86-64 in a fresh virtual environment. From the repository root run

```bash
python -m pip install -r study/requirements.txt
python verify.py
(cd extension && python check.py)
(cd study && python verify.py)
```

To regenerate experiments, follow the [extension instructions](extension/README.md) and the [industrial study instructions](study/README.md) from their respective directories. Regeneration overwrites the corresponding outputs. The prepared [cycle summaries](study/cycles.csv) are derived from [UCI Condition Monitoring of Hydraulic Systems](https://doi.org/10.24432/C5CW21) by Helwig, Pignanelli and Schütze, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The extraction script computes each physical channel’s mean, standard deviation, minimum and maximum per cycle.

### What changed

- Making all features eligible raised simulated conditional recovery from 10.0% to 76.5% while increasing mean review burden from 1.58 to 6.51 features per fit.
- Split-preserving recoding reduced interventional SHAP reconstruction failures from 7,946 to zero over 24,000 row–fit evaluations at the 0.00001 threshold. Predictions and leaf assignments stayed identical.
- Expanding-window CatBoost achieved the highest mean SECOM AUROC (0.637). Its individual period scores ranged from 0.491 to 0.731.
- On the hydraulic rig, skipping the four leading sensors lowered mean Jaccard overlap from 0.801 to 0.290. Component labels establish operating conditions, not individual sensor defects.
- Budgeted CFCA recall at three was 5.0% on Drive and 0% on SECOM. Paired SHAP reached 98.2% and 71.1% with access to clean counterparts. Direct input comparison recovered every injected change with that same advantage.

![SECOM future-period results](study/periods.png)

## Reproduce the original replication (Sections 3–6)

Use Python 3.12 in a fresh environment. Run from the repository root on the master branch. Input files are already in data/. The four experiment commands overwrite their corresponding JSON outputs. Run verify.py first to check the archived results.

```bash
python -m pip install -r requirements-audit.txt
python verify.py
python audit.py
python secom_audit.py
python controls.py
python followup.py
python verify.py
python analysis_figures.py
```

The scripts use up to four joblib workers. Tested on Python 3.12.16. Small numerical differences can affect tied ranks. The verification script checks the original input bytes, so use LF line endings. It also checks a duplicate-column counterexample, screen behaviour and stored summaries. Each refit checks TreeSHAP additivity.

## Results

- [Drive](drive_audit.json) uses 6,000 training rows, 600 discovery rows and 600 confirmation rows from [UCI Sensorless Drive Diagnosis](https://doi.org/10.24432/C5VP5F). Across 20 bootstrap refits, mean pairwise rank correlation was 0.961 for SHAP, 0.583 for five-repeat accuracy PFI and 0.463 for its first repeat. With global exclusion 15, local top three and at least three hits, one feature-fit pair passed discovery and none repeated.
- [SECOM](secom_audit.json) uses 967 training rows and two 300-row audit sets from [UCI SECOM](https://doi.org/10.24432/C54305). After training-pool filtering, 450 columns remained. Mean rank correlation was 0.258. One of three discovery pairs repeated with global exclusion 150, top three and three hits.
- [Controls](controls.json) contain 100 fits with seeds 0–19 at five gate probabilities. The repeated screen excluding five missed the conditional feature in all 80 positive fits. At zero gate probability all columns outside the four main predictors are irrelevant.
- [Follow-up](followup.json) uses fresh seeds 100–119. Excluding four instead of five increased conditional feature recovery from 3 to 59 of 80. This was exploratory. For two review slots after excluding four, mean magnitude recovered the conditional feature most often and peak magnitude recovered the gate most often.

![Rank stability across refits](stability.png)

![Sensitivity to the global cutoff](cutoff.png)

## Reading the outputs

All real feature IDs are one-based. Each JSON contains summary and fits. Drive keys g-k-mD and g-k-mC store the discovery and confirmation feature lists. Summary entries give discovery count, intersection count and intersection frequencies by feature. SECOM D and C suffixes specify minimum hits. Its third summary count is the maximum recurrence of any column. Stability arrays give the mean and empirical 10th and 90th percentiles of 190 dependent pairwise correlations. They are descriptive.

In controls, triples count conditional-feature selections, noise selections among columns 7–12 and total selections. In followup, triples count conditional-feature selections, gate selections and noise selections. Numeric keys 4 and 5 are repeated screens. The fixed-budget methods mean, peak and hits use only discovery rows. analysis_figures.py prints paired differences and exploratory 95% percentile intervals, resampling complete seed blocks across positive rates 10,000 times. Index 0 denotes the conditional feature and 1 denotes the gate.

## Historical material

The older run_experiments_batched.py, run_exp15.py, generate_all_figures.py, requirements.txt, results/, figures/ and kitti_raw/ are retained for provenance. They are superseded for the revised study. Do not combine their results with this analysis. In particular the old experiment 2 kept the model fixed, experiment 3 used a single-row null for an any-row event, experiment 8 used synthetic variables and experiment 10 used only camera-derived features with a constructed label. The 39.3% figure was simulated occlusion prevalence. No measured LiDAR dependence, feature-specific significance or general superiority over other explainers is claimed.

Input data retain their respective source terms. See LICENSE for code licensing.
