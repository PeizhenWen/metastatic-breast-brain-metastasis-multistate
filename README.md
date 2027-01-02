# Central nervous system metastasis in metastatic breast cancer: competing mortality, genomic prediction, and contemporary survival

Reproducible Python and R multi-state competing-risk, genomic prediction, overlap-weighted era survival, and decision-curve analysis scripts, independent R 4.5.3 dual-engine verification suite, vector figure code, and frozen aggregate summary tables for central nervous system metastasis in metastatic breast cancer. All analyses rely exclusively on open-access cBioPortal public datasets (MSK-CHORD and MSK-IMPACT breast cancer cohorts).

> **Versioning note:** The immutable `v1.0-submitted` tag preserves the initial submission snapshot, while the `main` branch provides the updated reproducible analysis suite and frozen aggregate results.

## Contents

### `code/`
- `code/01_fetch_supplemental_cbioportal.py`
- `code/02_prepare_master_cohorts.py`
- `code/03_r_multistate_competing_risk.R`
- `code/04_dca_era_and_external_validation.py`
- `code/05_landmark_competing_risk_analysis.py`
- `code/06_finegray_ridge_ph.R`
- `code/07_full_recompute_and_sensitivities.py`
- `code/08_r_full_crosscheck.R`
- `code/09_generate_figures.py`

### `results/`
- `results/aj_curve_ancestry.csv`
- `results/aj_curve_genomic_tier.csv`
- `results/aj_curve_subtype.csv`
- `results/aj_curve_wgd.csv`
- `results/calibration_deciles_24m_m3.csv`
- `results/cif_overall.csv`
- `results/cif_subtype.csv`
- `results/cohort_flow_counts.json`
- `results/dca_curve_m1_m12.csv`
- `results/dca_curve_m1_m24.csv`
- `results/dca_curve_m3_m12.csv`
- `results/dca_curve_m3_m24.csv`
- `results/km_era.csv`
- `results/km_era_tcns.csv`
- `results/km_era_tm1.csv`
- `results/landmark_primary_results.json`
- `results/landmark_r_extra.json`
- `results/master_results.json`
- `results/python_extended_audit.json`
- `results/r_core_results.json`
- `results/r_full_crosscheck.json`

### `environment/`
- `environment/python_environment.txt`
- `environment/r_session_info.txt`
- `environment/manifest_sha256.json`

## Reproduction

1. Install the Python (3.10) and R (4.5.3) package dependencies recorded in `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Obtain the open-access public datasets from their upstream repositories as documented in the data-preparation scripts inside `code/`.
3. Execute the primary Python analytical scripts and the independent R 4.5.3 cross-verification scripts inside `code/` to regenerate the aggregate outputs in `results/`.
4. Execute the figure-generation script(s) inside `code/` to reproduce the publication vector figures.
5. Verify file integrity of all scripts and frozen aggregate outputs against `environment/manifest_sha256.json`.
