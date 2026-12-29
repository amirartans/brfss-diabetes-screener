# Adaptive-length diabetes risk questionnaire (BRFSS 2015-2025)

Code for the article "An Adaptive-Length Diabetes Risk Questionnaire: Development and Temporal Validation
in the Behavioral Risk Factor Surveillance System, 2015-2025"
(Amir Arta Naeimi Sadigh).

## Data
- `data/diabetes_012_health_indicators_brfss2015.csv` from Kaggle (alexteboul/diabetes-health-indicators-dataset).
- CDC files `LLCP<year>XPT.zip` for 2015, 2017, 2019, 2021, 2023 and 2025, from
  `https://www.cdc.gov/brfss/annual_data/<year>/files/`, unzipped to `cdc/x<year>/`.

## Run (Python 3.12)
    python 15_main.py tune ; python 15_main.py main
    python 16_adaptive.py
    python 17_secondary.py imb ; python 17_secondary.py rest
    python 13_duplicates_leakage_or_collision.py A   # also B and C
    python 14_collision_null.py
    for y in 2015 2017 2019 2021 2023 2025; do python 18_prepare_waves.py $y; done
    python 19_duplicate_identity.py ; python 21_duplicates_all_waves.py
    python 20_temporal_validation.py
    python 23_participants_and_errors.py
    python 24_weighted_and_recalibration.py
    python 25_adaptive_after_recalibration.py
    python 22_figures.py
    python 26_figure_excel.py

Create `figures/` first. Results behind every table are stored in `results/`.
Supplementary tables are in `Supplementary_Tables.pdf`.

## Changes from version 2.0.0
- BRFSS 2025 is added to the validation. The model and stopping rule are unchanged.
- New survey-weighted estimates (`24`) and recalibration by race and ethnicity on 2023 data, tested on 2025 data (`24`, `25`).

## Changes from version 1.0.0
- All respondents are kept. Version 1 deleted 23,899 duplicate rows, which are different people.
- Rows with the same answers are kept in the same part of the split.
- The DeLong variance is corrected (the control component was not centred in `v1_legacy/09`).
  The effect on the version 1 intervals was small.
- The adaptive questionnaire and the validation in later surveys are new.
- The version 1 scripts are kept unchanged in `v1_legacy/` for reference.
