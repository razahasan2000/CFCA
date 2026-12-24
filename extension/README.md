# Supplementary File 1 — CFCA extended experiments

Use the original repository at https://github.com/razahasan2000/CFCA/tree/982499651a26778d00ea9c9b95c5dc63b004dfaa for the real datasets and Sections 3–6. Extract this archive at that checkout's root, leaving extension/ alongside data/. The scripts use Python 3.12.16. They read only the two original SECOM files and locally generated data. Keep a copy of the archive if you wish to compare outputs before and after regeneration.

From extension/ run in a fresh Python environment

    python -m pip install -r requirements-audit.txt
    python stress.py
    python unscaled.py
    python repair.py
    python diagnostic.py
    python temporal.py
    python report.py
    python check.py

Run report.py and check.py alone to verify the supplied results. No network calls occur during the analyses. Repeated fits for verification are not additional independent runs.

## Output guide

- stress.csv contains 480 fits with seeds 300–319. Rows are matched across the two model families, three generator variants, two gate probabilities and two refits. rho repeats within each pair. g0, g4 and g5 indicate selection of column 6 in both evaluation sets. gate, burden, null and x7 prefixes denote gate inclusion, total selected, included columns 8–12 and column 7 inclusion. rankD and rankC give global rank of column 6. mean, peak, q95 and count give discovery-only selections under an unrestricted two-slot budget. flip_active and flip_other are fractions of predictions changed by a sign flip. conditions.csv and intervals.csv summarise these outcomes. screening.png is Figure 3.
- unscaled.json holds the original path-dependent reference for comparison. repaired.json is Table 6. repair.py recodes split thresholds on an explanatory copy of a fitted model and checks exact leaf and probability equivalence on all inputs. The original forest supplies the predictions and the path-dependent results. Background seed 2026 selects the same 32 training indices within each split. In diagnostic.py internal additivity checks are disabled solely to measure failures directly. Repaired row residuals must be below 1e-5. residuals.csv contains Appendix B1. No post-hoc adjustment of contributions is used.
- temporal.py is an additional refit sensitivity analysis with 16 background rows and ordinal training-level encoding. secom.json is Table B2. This is distinct from repairing the fitted model. industrial.csv includes all variants. In JSON, D and C are feature lists and mean contains mean absolute attribution in retained column order. *_ids.txt maps those positions to one-based source columns. Prefixes repaired_, unscaled_ and no prefix correspond to repair.py, unscaled.py and temporal.py respectively.
- The original repository's SECOM script chooses the predicted class. The extension uses positive-class probabilities across both reference methods. Small floating-point differences can change ties and rankings even with complementary binary outputs.
