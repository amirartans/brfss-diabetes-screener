# BRFSS 2015 Diabetes Risk Screening — Analysis Code

Analysis code for the journal article:

> **Balancing predictive performance, questionnaire burden, and inference latency:
> a deployment-oriented machine learning framework for diabetes risk screening on BRFSS 2015**
>
> Amir Arta Naeimi Sadigh, Independent Researcher, Semnan, Iran

This repository contains the complete, seeded analysis pipeline behind the paper:
data preparation and global deduplication, six class-imbalance strategies with
isotonic recalibration, model tuning, final models with ROC/PR/calibration
evaluation, permutation-importance feature reduction with 5/9/15-item
questionnaire tiers, persona case studies, serving latency benchmarks,
duplicate-handling sensitivity scenarios (S1/S2/S3), reference screeners
(an adapted CDC/ADA prediabetes risk test and a simple clinical score),
DeLong tests and decision-curve analysis, subgroup audits (sex, age, income,
education), and the controlled resampling-order demonstration (SMOTE before
vs. after the train–test split).

## Data

Place the public dataset files in `./data/` (not distributed here):

- Kaggle — *Diabetes Health Indicators Dataset* (A. Teboul):
  https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset
  - `diabetes_012_health_indicators_brfss2015.csv` (required by all scripts)
  - `diabetes_binary_5050split_health_indicators_brfss2015.csv` (required by
    script 12; auto-downloaded from a public mirror on first run if absent)
- Underlying survey: CDC BRFSS 2015 —
  https://www.cdc.gov/brfss/annual_data/annual_2015.html

## Environment

Python 3.12 with the pinned versions in `requirements.txt`. All random seeds
are fixed (42); every deterministic number in the paper (AUCs, F1, calibration,
DeLong tests, decision-curve net benefits, confusion matrices, feature sets)
is exactly reproducible. Latency percentiles and fit times vary slightly
between sessions and machines; the paper reports one benchmark session.

## Run (in order)

```
python 01_data_preparation.py        # dedup, splits, descriptives (Tables 1-3; Fig 1-3)
python 02_imbalance_strategies.py    # six strategies + isotonic recalibration (Table 4)
python 03_model_tuning.py            # grid search (Table 5)
python 04_final_models.py            # final models, ROC/PR/calibration (Table 6; Fig 5, 8)
python 05_importance_reduction_personas.py  # importance, subsets, backward elimination,
                                            # 5/9/15-item tiers, personas (Fig 6, 7; Table 8)
python 06_latency_benchmark.py       # serving benchmarks (Tables 7 and 9; Fig 9)
python 07_sensitivity_duplicate_handling.py # S1/S2/S3 scenarios (Table 11; Section 4.12)
python 08_reference_screeners.py     # adapted CDC/ADA test + simple score (Table 10)
python 09_delong_decision_curve.py   # DeLong tests + decision curve (Fig 10)
python 10_make_figures.py            # all figures (1-10)
python 11_round2_sensitivity_decomposition.py  # twin/non-twin AUC (S2, S3), clean-core
                                   # comparison (T1/T2/T3), matched-specificity sensitivity,
                                   # screener cut-off tables, no-diagnosed-diabetes
                                   # subgroup, 5-seed stability (Sections 3.12, 4.11, 4.12)
python 12_round3_subgroups_resampling.py  # questionable-item sensitivity (drop alcohol /
                                   # drop CholCheck), subgroup AUC + calibration
                                   # slope/intercept (Table 12), resampling-order
                                   # demonstration (Sections 3.13, 3.14, 4.7, 4.13, 4.14)
```

Outputs are written to `./results/` (JSON) and `./figures/` (PNG).
Total runtime is approximately 23 minutes on 2 CPU cores.

## Reproducibility notes

- The greedy backward elimination (script 05) removes the lowest
  permutation-importance feature iteratively. The removal order among
  statistically inert features (importance ties at ~0.0003) can vary between
  library versions, but the resulting 10-item set, the six inert items, and
  all quoted AUC values are identical.
- `09_delong_decision_curve.py` recomputes the reference-screener scores
  internally (identical logic to script 08) so it can run standalone after 04.
- Script 11 needs the outputs of 01, 04, 07 and 08 and adds about 8 minutes.
- Script 12 needs the outputs of 01 and 04 and adds about 3 minutes plus the
  50/50 file download on first run.

## Reporting

The study follows the TRIPOD+AI reporting guideline (Collins et al., BMJ
2024;385:e078378).

## Citation

If you use this code, please cite the associated journal article and this
software archive (a DOI is issued on the Zenodo record for each release):

```bibtex
@software{naeimi_sadigh_brfss2026,
  author  = {Naeimi Sadigh, Amir Arta},
  title   = {Analysis code for: Balancing predictive performance, questionnaire
             burden, and inference latency: a deployment-oriented machine
             learning framework for diabetes risk screening on BRFSS 2015},
  year    = {2026},
  version = {1.0.0},
  license = {MIT}
}
```

## License

MIT — see [LICENSE](LICENSE).
