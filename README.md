# Central Nervous System Metastasis in Metastatic Breast Cancer: Competing Mortality, Genomic Prediction, and Contemporary Survival

Data-acquisition scripts, statistical models, figure code, and aggregate summary files accompanying the study above. All analyses use publicly accessible datasets.

## Contents

### `code/`
- `code/01_prepare_master_cohorts.py`
- `code/02_r_multistate_competing_risk.R`
- `code/03_dca_era_and_external_validation.py`
- `code/07_landmark_upgrade.py`
- `code/07b_finegray_ridge_ph.R`
- `code/fetch_supplemental_cbioportal.py`

### `results/`
- `results/master_results.json`
- `results/r_core_results.json`
- `results/raw_data_sha256.json`

### `environment/`
- `environment/raw_data_sha256.json`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python and/or R dependencies listed in `environment/`.
2. Retrieve the public source datasets using the acquisition scripts in `code/`.
3. Execute the analytical and statistical scripts in `code/` to regenerate `results/master_results.json` and derived summary tables.
4. Run the figure-generation script(s) in `code/` to reproduce the publication figures in `figures/`.
