# CFCA | When stable rankings miss conditional features

This replication evaluates Consistent Feature Contribution Aggregation as a descriptive screen for model behaviour. Global importance is standard mean absolute TreeSHAP. A flagged feature is a candidate for inspection. The results do not establish safety, causality or a controlled false discovery rate.

## Reproduce the revised study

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
