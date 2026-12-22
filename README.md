# Adaptive-length diabetes risk questionnaire (BRFSS 2015-2023)

Code for the article "An adaptive-length diabetes risk questionnaire: development,
temporal validation in one million US survey respondents, and a re-examination of duplicate records"
(Amir Arta Naeimi Sadigh).

## Data
- `data/diabetes_012_health_indicators_brfss2015.csv` from Kaggle (alexteboul/diabetes-health-indicators-dataset).
- CDC files `LLCP<year>XPT.zip` for 2015, 2017, 2019, 2021 and 2023, from
  `https://www.cdc.gov/brfss/annual_data/<year>/files/`, unzipped to `cdc/x<year>/`.

## Run (Python 3.12)
    python 15_main.py tune ; python 15_main.py main
    python 16_adaptive.py
    python 17_secondary.py imb ; python 17_secondary.py rest
    python 13_duplicates_leakage_or_collision.py A   # also B and C
    python 14_collision_null.py
    for y in 2015 2017 2019 2021 2023; do python 18_prepare_waves.py $y; done
    python 19_duplicate_identity.py ; python 21_duplicates_all_waves.py
    python 20_temporal_validation.py
    python 23_participants_and_errors.py
    python 22_figures.py

Create `figures/` first. Results behind every table are stored in `results/`.

## Changes from version 1.0.0
- All respondents are kept. Version 1 deleted 23,899 duplicate rows, which are different people.
- Rows with the same answers are kept in the same part of the split.
- The DeLong variance is corrected (the control component was not centred in `v1_legacy/09`).
  The effect on the version 1 intervals was small.
- The adaptive questionnaire and the validation in four later surveys are new.
- The version 1 scripts are kept unchanged in `v1_legacy/` for reference.
