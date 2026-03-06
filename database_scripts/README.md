# Database-Dependent Scripts (Reference Only)

These scripts require access to the raw telematics database (TimescaleDB/PostgreSQL)
and **cannot be run** with the public dataset alone.

They are provided for **methodological transparency** — reviewers can inspect the
exact queries, filters, and computations used to produce the intermediate results.

## Pre-computed outputs

The outputs of these scripts are provided as pre-computed JSON files in
`../data/intermediate_results/`. Downstream analyses in `../reproducible_analysis/`
use these pre-computed results and can be run without database access.

## Database access

Raw telematics data contain proprietary vehicle identifiers and driving patterns.
De-identified session-level data are available from the corresponding author upon
reasonable request, subject to a data use agreement.

## Scripts

| Directory | Output | Description |
|-----------|--------|-------------|
| `000_dataset_construction/` | `battery_epidemiology_anonymized.csv` | Extract profiles → health indicators → merge |
| `001_dq_rigorous_comparison/` | `dq_rigorous.json` | Slow-charge dQ with CC filter (Precision=88%, Recall=91%) |
| `002_multiwindow_consistency/` | `multiwindow_consistency.json` | Voltage window sensitivity (CV 4.3–7.1%) |
| `005_dqdv_peak_extraction/` | `dq_features.json`, `dq_phase6/7` | dQ/dV peak voltage extraction and cross-validation |
| `007_ground_truth_validation/` | `ground_truth.json` | CC-CV capacity ground truth (rho=0.913) |

## Credentials

Database credentials are replaced with placeholders (`DB_USER`, `DB_PASSWORD`).
Replace with actual credentials if you have database access.
