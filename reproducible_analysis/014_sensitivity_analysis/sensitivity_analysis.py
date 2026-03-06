import os
#!/usr/bin/env python3
"""
Sensitivity / Robustness Analysis for v15 Revision
- Unfiltered Spearman correlations (dQ vs BMS SOH) with bootstrap 95% CI
- CC-filtered correlations (from v10_dq_rigorous_v2.json) with Fisher z-transform 95% CI
- Ground truth dQ CV per platform
"""

import json
import numpy as np
import pandas as pd
from scipy import stats

np.random.seed(42)

BASE = '../analyses'

# === Load data ===
df = pd.read_csv(f'{BASE}/000_0218_dataset_construction/data/v10_merged.csv')
rigorous = json.load(open(f'{BASE}/001_0220_dq_rigorous_comparison/data/v10_dq_rigorous_v2.json'))
gt = json.load(open(f'{BASE}/007_0226_ground_truth_validation/data/v12_ground_truth_results.json'))

platform_map = {
    'EV6_platform': 'EV6',
    'IONIQ5': 'IONIQ5',
    'Commercial_90S': 'Commercial',
    'Niro_Kona_98S': 'Niro_Kona',
}

rigorous_map = {
    'EV6': 'EV6',
    'IONIQ5': 'IONIQ5',
    'Commercial': 'Commercial',
    'Niro_Kona': 'Niro_Kona',
}

def fisher_z_ci(rho, n, alpha=0.05):
    """Fisher z-transform CI for correlation coefficient."""
    if n < 4 or np.isnan(rho):
        return (np.nan, np.nan)
    z = 0.5 * np.log((1 + rho) / (1 - rho))
    se = 1.0 / np.sqrt(n - 3)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    z_lo = z - z_crit * se
    z_hi = z + z_crit * se
    # Back-transform
    rho_lo = (np.exp(2 * z_lo) - 1) / (np.exp(2 * z_lo) + 1)
    rho_hi = (np.exp(2 * z_hi) - 1) / (np.exp(2 * z_hi) + 1)
    return (rho_lo, rho_hi)

results = {}

for subgroup, name in platform_map.items():
    sub = df[df['analysis_subgroup'] == subgroup]
    both = sub[sub['dq_median'].notna() & sub['bms_soh'].notna()]
    
    # Unfiltered Spearman
    n_unf = len(both)
    if n_unf >= 5:
        rho_unf, p_unf = stats.spearmanr(both['dq_median'], both['bms_soh'])
    else:
        rho_unf, p_unf = np.nan, np.nan
    
    # Bootstrap CI for unfiltered (1000 resamples)
    n_boot = 1000
    boot_rhos = []
    dq_vals = both['dq_median'].values
    soh_vals = both['bms_soh'].values
    for _ in range(n_boot):
        idx = np.random.choice(n_unf, size=n_unf, replace=True)
        dq_b = dq_vals[idx]
        soh_b = soh_vals[idx]
        if len(np.unique(dq_b)) > 2 and len(np.unique(soh_b)) > 2:
            r, _ = stats.spearmanr(dq_b, soh_b)
            boot_rhos.append(r)
    boot_arr = np.array(boot_rhos)
    ci_unf_boot = (np.percentile(boot_arr, 2.5), np.percentile(boot_arr, 97.5))
    
    # CC-filtered from rigorous data
    rig = rigorous[rigorous_map[name]]
    n_cc = rig['n_with_soh']
    rho_cc = rig['rho']
    rho_cc_p = rig.get('rho_p', np.nan)
    
    # Fisher z-transform CI for CC-filtered
    ci_cc = fisher_z_ci(rho_cc, n_cc)
    
    # Ground truth CV
    gt_map = {'EV6': 'EV6_platform', 'IONIQ5': 'IONIQ5',
              'Commercial': 'Commercial_90S', 'Niro_Kona': 'Niro_Kona_98S'}
    gt_data = gt['results'].get(gt_map[name], {})
    gt_n = gt_data.get('n_vehicles', 0)
    wide_dq = gt_data.get('wide_dq_median', [])
    if wide_dq:
        wide_arr = np.array(wide_dq)
        gt_cv = (wide_arr.std() / wide_arr.mean()) * 100
    else:
        gt_cv = np.nan
    
    results[name] = {
        'n_unfiltered': int(n_unf),
        'rho_unfiltered': round(float(rho_unf), 4),
        'p_unfiltered': float(p_unf),
        'ci_unfiltered_95': [round(float(ci_unf_boot[0]), 4), round(float(ci_unf_boot[1]), 4)],
        'n_cc_filtered': int(n_cc),
        'rho_cc_filtered': round(float(rho_cc), 4),
        'p_cc_filtered': float(rho_cc_p),
        'ci_cc_fisher_95': [round(float(ci_cc[0]), 4), round(float(ci_cc[1]), 4)],
        'ground_truth_n': int(gt_n),
        'ground_truth_dq_cv_pct': round(float(gt_cv), 1) if not np.isnan(gt_cv) else None,
    }
    
    sig_unf = '***' if p_unf < 0.001 else ('**' if p_unf < 0.01 else ('*' if p_unf < 0.05 else ('†' if p_unf < 0.1 else '')))
    sig_cc = '***' if rho_cc_p < 0.001 else ('**' if rho_cc_p < 0.01 else ('*' if rho_cc_p < 0.05 else ('†' if rho_cc_p < 0.1 else '')))
    
    print(f"\n{name}:")
    print(f"  Unfiltered: n={n_unf}, ρ={rho_unf:.4f}{sig_unf}, 95%CI [{ci_unf_boot[0]:.4f}, {ci_unf_boot[1]:.4f}]")
    print(f"  CC-filtered: n={n_cc}, ρ={rho_cc:.4f}{sig_cc}, Fisher 95%CI [{ci_cc[0]:.4f}, {ci_cc[1]:.4f}]")
    print(f"  Ground truth dQ CV: {gt_cv:.1f}% (n={gt_n})")

# Save
out_path = f'{BASE}/014_0301_sensitivity_analysis/data/sensitivity_results.json'
with open(out_path, 'w') as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved to {out_path}")

# Print LaTeX-ready table
print("\n\n=== Supplementary Table: Sensitivity Analysis ===")
print("\\begin{tabular}{@{}lcccccccc@{}}")
print("\\toprule")
print("Platform & $n_{\\text{unf}}$ & $\\rho_{\\text{unf}}$ & 95\\% CI$_{\\text{unf}}$ & $n_{\\text{CC}}$ & $\\rho_{\\text{CC}}$ & 95\\% CI$_{\\text{CC}}$ & GT dQ CV \\\\")
print("\\midrule")
for name in ['Commercial', 'EV6', 'Niro_Kona', 'IONIQ5']:
    r = results[name]
    display = name.replace('_', '/')
    sig_unf = '***' if r['p_unfiltered'] < 0.001 else ('**' if r['p_unfiltered'] < 0.01 else ('*' if r['p_unfiltered'] < 0.05 else ('$^\\dagger$' if r['p_unfiltered'] < 0.1 else '')))
    sig_cc = '***' if r['p_cc_filtered'] < 0.001 else ('**' if r['p_cc_filtered'] < 0.01 else ('*' if r['p_cc_filtered'] < 0.05 else ('$^\\dagger$' if r['p_cc_filtered'] < 0.1 else '')))
    ci_u = r['ci_unfiltered_95']
    ci_c = r['ci_cc_fisher_95']
    gt_cv = f"{r['ground_truth_dq_cv_pct']:.1f}\\%" if r['ground_truth_dq_cv_pct'] else 'N/A'
    print(f"{display} & {r['n_unfiltered']} & {r['rho_unfiltered']:.3f}{sig_unf} & [{ci_u[0]:.3f}, {ci_u[1]:.3f}] & {r['n_cc_filtered']} & {r['rho_cc_filtered']:.3f}{sig_cc} & [{ci_c[0]:.3f}, {ci_c[1]:.3f}] & {gt_cv} \\\\")
print("\\bottomrule")
print("\\end{tabular}")
