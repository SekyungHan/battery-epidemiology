# Battery Epidemiology — Data and Code

Accompanying repository for:

> **Battery health reporting fails independent validation across manufacturers**
>
> Sekyung Han & Kyungkak Kim

## What is provided

### 1. De-identified dataset (`data/`)

| File | Description | Rows | Columns |
|------|-------------|------|---------|
| `battery_epidemiology_anonymized.csv` | Vehicle-level summary statistics | 1,114 | 54 |
| `validate_reproducibility.py` | Validation script (reproduces key paper statistics) | — | — |

- **1,114 EVs** from Hyundai, Kia, Genesis, Audi, and Volkswagen
- Original vehicle IDs replaced with `V0001`–`V1114` (shuffled, random_state=42)
- Timestamps removed, mileage rounded to nearest 1,000 km
- See column descriptions in `data/COLUMNS.md`

**What is NOT included**: Raw telematics time-series data (second-level voltage, current, temperature records) contain proprietary vehicle identifiers and driving patterns. De-identified session-level data are available from the corresponding author upon reasonable request.

### 2. Intermediate analysis results (`data/intermediate_results/`)

Pre-computed results from database-dependent analyses. These enable downstream reproducible scripts to run without raw data access.

| File | Source analysis | Description | Paper reference |
|------|---------------|-------------|-----------------|
| `dq_rigorous.json` | 001 | Slow-charge capacity (dQ) gap by manufacturer | Table 1, Fig 3 |
| `multiwindow_consistency.json` | 002 | Voltage window sensitivity (CV 4.3–7.1%) | Methods |
| `wdf_results.json` | 004 | WDF regression: usage → degradation | Fig 4, ED Fig 1 |
| `dq_features.json` | 005 | Per-vehicle dQ/dV peak voltage features | Fig 5, ED Fig 2 |
| `dq_phase6_generalizability.json` | 005 | LOSO cross-validation results | ED Fig 3b |
| `dq_phase7_transfer_learning.json` | 005 | Cross-platform transfer learning | Fig 8, ED Fig 3a |
| `ground_truth.json` | 007 | CC-CV ground truth correlation (rho=0.913) | Methods |
| `trajectory.json` | 008 | Longitudinal degradation trajectories | Fig 3 |
| `warranty_misclassification.json` | 011 | Warranty misclassification analysis | Fig 5 |
| `sensitivity.json` | 014 | Bootstrap CI, Fisher z, robustness checks | Table 2 |
| `within_model_pooled.json` | 015 | PCA-5 within-model pooled analysis | Fig 4, ED Fig 1 |

### 3. Reproducible analysis scripts (`reproducible_analysis/`)

These scripts run on the **public dataset + intermediate results** without database access.

| Script | Input | Output | Paper reference |
|--------|-------|--------|-----------------|
| `004_wdf_usage_patterns/wdf_usage_patterns.py` | anonymized CSV | WDF regression results | Fig 4, ED Fig 1 |
| `014_sensitivity_analysis/sensitivity_analysis.py` | anonymized CSV + JSONs | Bootstrap CIs, Fisher z | Table 2 |
| `015_within_model_pooled/analyze.py` | anonymized CSV + dQ features | PCA-5 within-model results | Fig 4, ED Fig 1 |
| `015_within_model_pooled/generate_figures.py` | pooled results + CSV | Figures | Fig 4 |

**How to run:**
```bash
cd code_release_v2

# Install dependencies
pip install -r requirements.txt

# WDF analysis (Table 1 R², Fig 4 data)
python reproducible_analysis/004_wdf_usage_patterns/wdf_usage_patterns.py \
    --data data/battery_epidemiology_anonymized.csv \
    --outdir figures/

# Sensitivity analysis (Table 2)
cd reproducible_analysis/014_sensitivity_analysis/
python sensitivity_analysis.py

# Within-model pooled analysis (ED Fig 1)
cd ../015_within_model_pooled/
python analyze.py
python generate_figures.py
```

### 4. Figure generation (`generate_figures.py`)

Master script that generates all paper figures from intermediate results. Reads from `data/intermediate_results/` and `data/battery_epidemiology_anonymized.csv`.

**Note**: This script uses paths from the original analysis pipeline. To run it in this repository, set the environment variable:
```bash
export BATTERY_DATA_DIR=./data
python generate_figures.py
```

### 5. Database-dependent scripts (`database_scripts/`)

Reference implementations of analyses that require access to the raw telematics database. **These cannot be run without database access** but are provided for methodological transparency.

| Directory | Description | Database queries |
|-----------|-------------|-----------------|
| `000_dataset_construction/` | Extract vehicle profiles, compute health indicators, merge | TimescaleDB: raw voltage/current/temperature series |
| `001_dq_rigorous_comparison/` | Rigorous slow-charge dQ extraction with physics filters | TimescaleDB: charging session data |
| `002_multiwindow_consistency/` | Multi-voltage-window sensitivity analysis | TimescaleDB: charging profiles |
| `005_dqdv_peak_extraction/` | dQ/dV peak voltage feature extraction | TimescaleDB: high-resolution charge curves |
| `007_ground_truth_validation/` | CC-CV ground truth capacity correlation | TimescaleDB: constant-current charge episodes |

The outputs of these scripts are provided as pre-computed intermediate results in `data/intermediate_results/`.

## Reproduction guide

### Level 1: Verify dataset statistics (no code execution needed)
```bash
python data/validate_reproducibility.py
```
Checks: group counts, dQ-SOH Spearman rho, WDF R² — all within ±0.01 of paper values.

### Level 2: Re-run public analyses
Run the scripts in `reproducible_analysis/` using the anonymized CSV and intermediate results.

### Level 3: Full pipeline (requires database access)
Contact the corresponding author for database access. Run scripts in `database_scripts/` in numerical order, then `reproducible_analysis/`, then `generate_figures.py`.

## Requirements

```
pandas>=1.5
numpy>=1.23
scipy>=1.10
scikit-learn>=1.2
matplotlib>=3.7
```

## License

- **Data**: CC-BY 4.0
- **Code**: MIT License
