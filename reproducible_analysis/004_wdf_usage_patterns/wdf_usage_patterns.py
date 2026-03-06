#!/usr/bin/env python3
"""
v10 Multi-Manufacturer Battery Epidemiology Analysis
=====================================================
8-Phase analysis pipeline on v10_merged.csv (DB-free).

Phase 1: WDF (PCA-Varimax) per subgroup
Phase 2: Hierarchical R² (km vs WDF)
Phase 3: Cross-manufacturer WDF pattern correlation ★NEW
Phase 4: SOC dose-response (Bradford Hill)
Phase 5: Same-km-band Q4-Q1
Phase 6: Hidden Health Gap (Group B: no BMS SOH) ★NEW
Phase 7: Independent indicator cross-validation
Phase 8: BMS SOH concordance (Group A only)

Input: data/v10_merged.csv
Output: data/v10_results.json + figures_v10/

Usage:
  cd ~/battery_paper
  python3 scripts/v10_analysis.py [--data data/v10_merged.csv]
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from scipy import stats
from scipy.stats import spearmanr, mannwhitneyu
import json
import os
import sys
import argparse
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.size': 11, 'axes.labelsize': 12, 'axes.titlesize': 13,
    'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10,
    'figure.dpi': 150, 'savefig.dpi': 300,
})

# === Bin definitions ===
SOC_BINS = [f"soc_bin_{i}" for i in range(10)]
TEMP_BINS = [f"temp_bin_{i}" for i in range(5)]
CRATE_BINS = [f"crate_bin_{i}" for i in range(5)]
ALL_BINS = SOC_BINS + TEMP_BINS + CRATE_BINS
BIN_LABELS = [
    '0-10%','10-20%','20-30%','30-40%','40-50%',
    '50-60%','60-70%','70-80%','80-90%','90-100%',
    '<5°C','5-15°C','15-25°C','25-35°C','>35°C',
    '<0.1C','0.1-0.3C','0.3-0.5C','0.5-1C','>1C'
]

# Health indicator targets (multiple)
HEALTH_TARGETS = {
    'dcir': 'dcir_standard_median',
    'kwh_per_soc': 'kwh_per_soc_median',
    'dq': 'dq_median',
    'thermal': 'thermal_imp_median',
    'cell_v': 'cell_v_std',
}

# Minimum sample size for WDF
MIN_N_WDF = 25


# ========================================
# Core WDF Functions (PCA-Varimax-Ridge)
# ========================================

def varimax(Phi, gamma=1.0, q=50, tol=1e-6):
    p, k = Phi.shape
    R = np.eye(k)
    d = 0
    for _ in range(q):
        L = Phi @ R
        M = L**3 - (gamma/p) * L @ np.diag(np.sum(L**2, axis=0))
        u, s, vt = np.linalg.svd(Phi.T @ M)
        R = u @ vt
        d_new = np.sum(s)
        if abs(d_new - d) < tol:
            break
        d = d_new
    return Phi @ R, R


def run_wdf(X, y, n_comp=4):
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X)
    cov = np.cov(X_std, rowvar=False)
    evals, evecs = np.linalg.eigh(cov)
    idx = np.argsort(evals)[::-1]
    evals_sorted = evals[idx]
    loadings = evecs[:, idx][:, :n_comp] * np.sqrt(evals_sorted[:n_comp])
    rotated, _ = varimax(loadings)
    LtL_inv = np.linalg.pinv(rotated.T @ rotated)
    fs = X_std @ rotated @ LtL_inv
    reg = LinearRegression().fit(fs, y)
    pred = reg.predict(fs)
    weights = rotated @ reg.coef_
    return {
        'weights': weights,
        'r2': r2_score(y, pred),
        'pred': pred,
        'rotated': rotated,
        'reg': reg,
        'scaler': scaler,
        'factor_scores': fs,
    }


def cv_wdf(X, y, n_comp=4, n_folds=5):
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    scores = []
    for tri, tei in kf.split(X):
        try:
            res = run_wdf(X[tri], y[tri], n_comp)
            X_te = res['scaler'].transform(X[tei])
            LtL_inv = np.linalg.pinv(res['rotated'].T @ res['rotated'])
            fs_te = X_te @ res['rotated'] @ LtL_inv
            pred_te = res['reg'].predict(fs_te)
            scores.append(r2_score(y[tei], pred_te))
        except:
            pass
    return np.mean(scores) if scores else None


def bootstrap_wdf(X, y, n_boot=500, n_comp=4):
    n = len(y)
    all_w, all_r2 = [], []
    np.random.seed(42)
    for _ in range(n_boot):
        idx = np.random.choice(n, n, replace=True)
        try:
            res = run_wdf(X[idx], y[idx], n_comp)
            all_w.append(res['weights'])
            all_r2.append(res['r2'])
        except:
            pass
    return np.array(all_w), np.array(all_r2)


# ========================================
# Phase 1: WDF per subgroup per target
# ========================================

def phase1_wdf(df, outdir):
    """Run WDF for each subgroup × health target combination."""
    print(f"\n{'='*70}")
    print("PHASE 1: WDF Analysis — All Subgroups × Health Targets")
    print(f"{'='*70}", flush=True)

    results = {}
    subgroups = df['analysis_subgroup'].value_counts()

    for sg_name in subgroups.index:
        sg_df = df[df['analysis_subgroup'] == sg_name]
        if len(sg_df) < MIN_N_WDF:
            continue

        sg_results = {}
        for target_key, target_col in HEALTH_TARGETS.items():
            # Quality filter
            if target_col == 'dcir_standard_median':
                mask = (sg_df[target_col].notna() & (sg_df[target_col] > 0) &
                        (sg_df[target_col] < 500) & (sg_df['n_dcir_standard'] >= 3))
            elif target_col == 'dq_median':
                mask = sg_df[target_col].notna() & (sg_df[target_col] > 0)
            elif target_col == 'kwh_per_soc_median':
                mask = sg_df[target_col].notna() & (sg_df[target_col] > 0)
            elif target_col == 'thermal_imp_median':
                mask = sg_df[target_col].notna() & (sg_df[target_col] > 0)
            elif target_col == 'cell_v_std':
                mask = sg_df[target_col].notna() & (sg_df[target_col] > 0)
            else:
                mask = sg_df[target_col].notna()

            gdf = sg_df[mask].dropna(subset=ALL_BINS)
            if len(gdf) < MIN_N_WDF:
                continue

            X = gdf[ALL_BINS].fillna(0).values
            y = gdf[target_col].values

            try:
                wdf_res = run_wdf(X, y)
                cv_r2 = cv_wdf(X, y)
                boot_w, boot_r2 = bootstrap_wdf(X, y, n_boot=500)

                n_sig = sum(
                    1 for i in range(20)
                    if np.percentile(boot_w[:, i], 2.5) > 0 or
                       np.percentile(boot_w[:, i], 97.5) < 0
                )

                sg_results[target_key] = {
                    'n': len(gdf),
                    'r2': round(float(wdf_res['r2']), 4),
                    'cv_r2': round(float(cv_r2), 4) if cv_r2 is not None else None,
                    'n_significant': n_sig,
                    'weights': [round(w, 6) for w in wdf_res['weights'].tolist()],
                    'boot_r2_ci': [round(float(np.percentile(boot_r2, 2.5)), 4),
                                   round(float(np.percentile(boot_r2, 97.5)), 4)],
                }
                print(f"  {sg_name}/{target_key}: n={len(gdf)}, "
                      f"R²={wdf_res['r2']:.3f}, CV={cv_r2:.3f}, "
                      f"sig={n_sig}/20", flush=True)
            except Exception as e:
                print(f"  {sg_name}/{target_key}: ERROR {e}", flush=True)

        if sg_results:
            results[sg_name] = sg_results

    return results


# ========================================
# Phase 2: Hierarchical R² (km vs WDF)
# ========================================

def phase2_hierarchical(df, outdir):
    """Compare km-only vs WDF R² for each subgroup × target."""
    print(f"\n{'='*70}")
    print("PHASE 2: Hierarchical R² (km-only vs WDF)")
    print(f"{'='*70}", flush=True)

    results = {}
    subgroups = df['analysis_subgroup'].value_counts()

    for sg_name in subgroups.index:
        sg_df = df[df['analysis_subgroup'] == sg_name]
        if len(sg_df) < MIN_N_WDF:
            continue

        sg_results = {}
        for target_key, target_col in HEALTH_TARGETS.items():
            mask = (sg_df[target_col].notna() & (sg_df[target_col] > 0) &
                    sg_df['max_mileage'].notna() & (sg_df['max_mileage'] > 0))

            if target_col == 'dcir_standard_median':
                mask = mask & (sg_df[target_col] < 500) & (sg_df['n_dcir_standard'] >= 3)

            gdf = sg_df[mask].dropna(subset=ALL_BINS)
            if len(gdf) < MIN_N_WDF:
                continue

            X_bins = gdf[ALL_BINS].fillna(0).values
            y = gdf[target_col].values
            km = gdf['max_mileage'].values.reshape(-1, 1)

            # km-only R²
            try:
                kf = KFold(n_splits=5, shuffle=True, random_state=42)
                pipe_km = Pipeline([('scaler', StandardScaler()),
                                    ('ridge', RidgeCV(alphas=[0.01,0.1,1,10,100]))])
                km_scores = cross_val_score(pipe_km, km, y, cv=kf, scoring='r2')
                km_r2 = float(np.mean(km_scores))
            except:
                km_r2 = None

            # WDF R² (already computed in Phase 1, but re-compute for consistency)
            try:
                wdf_r2 = cv_wdf(X_bins, y)
            except:
                wdf_r2 = None

            # Partial WDF: residuals after km
            try:
                pipe_km_fit = Pipeline([('scaler', StandardScaler()),
                                        ('ridge', RidgeCV(alphas=[0.01,0.1,1,10,100]))])
                pipe_km_fit.fit(km, y)
                residuals = y - pipe_km_fit.predict(km)
                partial_r2 = cv_wdf(X_bins, residuals)
            except:
                partial_r2 = None

            sg_results[target_key] = {
                'n': len(gdf),
                'km_only_r2': round(km_r2, 4) if km_r2 is not None else None,
                'wdf_r2': round(wdf_r2, 4) if wdf_r2 is not None else None,
                'partial_wdf_r2': round(partial_r2, 4) if partial_r2 is not None else None,
            }
            km_str = f"{km_r2:.3f}" if km_r2 is not None else "N/A"
            wdf_str = f"{wdf_r2:.3f}" if wdf_r2 is not None else "N/A"
            par_str = f"{partial_r2:.3f}" if partial_r2 is not None else "N/A"
            print(f"  {sg_name}/{target_key}: n={len(gdf)}, "
                  f"km={km_str}, WDF={wdf_str}, partial={par_str}", flush=True)

        if sg_results:
            results[sg_name] = sg_results

    return results


# ========================================
# Phase 3: Cross-manufacturer WDF pattern
# ========================================

def phase3_cross_manufacturer(df, phase1_results, outdir):
    """Compare WDF weight patterns across manufacturers."""
    print(f"\n{'='*70}")
    print("PHASE 3: Cross-Manufacturer WDF Pattern Correlation ★NEW")
    print(f"{'='*70}", flush=True)

    results = []

    # Get all subgroups with successful WDF
    sg_list = list(phase1_results.keys())

    for target_key in HEALTH_TARGETS:
        pairs_with_weights = []
        for sg in sg_list:
            if target_key in phase1_results[sg]:
                w = phase1_results[sg][target_key].get('weights')
                if w:
                    # Get manufacturer group for this subgroup
                    sg_df = df[df['analysis_subgroup'] == sg]
                    mfg = sg_df['manufacturer_group'].mode()
                    mfg_str = mfg.iloc[0] if len(mfg) > 0 else 'Unknown'
                    pairs_with_weights.append({
                        'subgroup': sg,
                        'manufacturer_group': mfg_str,
                        'weights': np.array(w),
                    })

        # Pairwise Spearman between all subgroup pairs
        for i in range(len(pairs_with_weights)):
            for j in range(i+1, len(pairs_with_weights)):
                p1, p2 = pairs_with_weights[i], pairs_with_weights[j]
                rho, pval = spearmanr(p1['weights'], p2['weights'])
                cross_mfg = p1['manufacturer_group'] != p2['manufacturer_group']

                entry = {
                    'target': target_key,
                    'sg1': p1['subgroup'],
                    'sg2': p2['subgroup'],
                    'mfg1': p1['manufacturer_group'],
                    'mfg2': p2['manufacturer_group'],
                    'cross_manufacturer': cross_mfg,
                    'spearman_rho': round(float(rho), 4),
                    'p_value': round(float(pval), 6),
                }
                results.append(entry)

                tag = "CROSS-MFG" if cross_mfg else "same-mfg"
                sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else 'ns'
                print(f"  [{tag}] {target_key}: {p1['subgroup']} ↔ {p2['subgroup']}: "
                      f"ρ={rho:.3f} ({sig})", flush=True)

    return results


# ========================================
# Phase 4: SOC dose-response
# ========================================

def phase4_dose_response(df, outdir):
    """Bradford Hill dose-response: SOC bin exposure vs health outcomes."""
    print(f"\n{'='*70}")
    print("PHASE 4: SOC Dose-Response (Bradford Hill)")
    print(f"{'='*70}", flush=True)

    results = {}
    subgroups = df['analysis_subgroup'].value_counts()

    for sg_name in subgroups.index:
        sg_df = df[df['analysis_subgroup'] == sg_name]
        if len(sg_df) < MIN_N_WDF:
            continue

        sg_results = {}
        for target_key, target_col in HEALTH_TARGETS.items():
            if target_col == 'dcir_standard_median':
                mask = (sg_df[target_col].notna() & (sg_df[target_col] > 0) &
                        (sg_df[target_col] < 500))
            else:
                mask = sg_df[target_col].notna() & (sg_df[target_col] > 0)

            gdf = sg_df[mask]
            if len(gdf) < MIN_N_WDF:
                continue

            y = gdf[target_col].values
            soc_results = []

            for i, soc_bin in enumerate(SOC_BINS):
                x = gdf[soc_bin].values
                if np.std(x) < 1e-6:
                    continue
                rho, pval = spearmanr(x, y)
                soc_results.append({
                    'bin': soc_bin,
                    'label': BIN_LABELS[i],
                    'rho': round(float(rho), 4),
                    'p': round(float(pval), 6),
                })

            if soc_results:
                # Identify protective (negative rho for DCIR/thermal, positive for dQ/kwh)
                sg_results[target_key] = {
                    'n': len(gdf),
                    'soc_correlations': soc_results,
                }

        if sg_results:
            results[sg_name] = sg_results
            # Print key findings
            for tk, tr in sg_results.items():
                sig = [s for s in tr['soc_correlations'] if s['p'] < 0.05]
                if sig:
                    top = max(sig, key=lambda s: abs(s['rho']))
                    print(f"  {sg_name}/{tk}: n={tr['n']}, top={top['label']} "
                          f"ρ={top['rho']:.3f} (p={top['p']:.4f})", flush=True)

    return results


# ========================================
# Phase 5: Same-km-band Q4-Q1
# ========================================

def phase5_same_km_band(df, outdir):
    """Within same mileage band, compare Q4 vs Q1 usage pattern quartiles."""
    print(f"\n{'='*70}")
    print("PHASE 5: Same-km-band Q4 vs Q1")
    print(f"{'='*70}", flush=True)

    results = {}
    subgroups = df['analysis_subgroup'].value_counts()

    for sg_name in subgroups.index:
        sg_df = df[df['analysis_subgroup'] == sg_name]
        if len(sg_df) < MIN_N_WDF:
            continue

        sg_results = {}
        for target_key, target_col in HEALTH_TARGETS.items():
            if target_col == 'dcir_standard_median':
                mask = (sg_df[target_col].notna() & (sg_df[target_col] > 0) &
                        (sg_df[target_col] < 500) &
                        sg_df['max_mileage'].notna() & (sg_df['max_mileage'] > 0))
            else:
                mask = (sg_df[target_col].notna() & (sg_df[target_col] > 0) &
                        sg_df['max_mileage'].notna() & (sg_df['max_mileage'] > 0))

            gdf = sg_df[mask].dropna(subset=ALL_BINS)
            if len(gdf) < MIN_N_WDF:
                continue

            X = gdf[ALL_BINS].fillna(0).values
            y = gdf[target_col].values
            km = gdf['max_mileage'].values

            # Bin by km quartiles
            km_q = np.percentile(km, [25, 50, 75])
            km_bands = []
            for qi in range(4):
                if qi == 0:
                    band_mask = km <= km_q[0]
                elif qi == 1:
                    band_mask = (km > km_q[0]) & (km <= km_q[1])
                elif qi == 2:
                    band_mask = (km > km_q[1]) & (km <= km_q[2])
                else:
                    band_mask = km > km_q[2]
                km_bands.append(band_mask)

            # Within each km band, compute WDF-predicted Q4-Q1 diff
            band_results = []
            for bi, band_mask in enumerate(km_bands):
                band_y = y[band_mask]
                band_X = X[band_mask]
                n_band = len(band_y)

                if n_band < 10:
                    band_results.append({'km_band': bi, 'n': n_band, 'status': 'insufficient'})
                    continue

                try:
                    wdf_res = run_wdf(band_X, band_y)
                    pred = wdf_res['pred']
                    q75 = np.percentile(pred, 75)
                    q25 = np.percentile(pred, 25)

                    q4_actual = band_y[pred > q75]
                    q1_actual = band_y[pred <= q25]

                    if len(q4_actual) >= 3 and len(q1_actual) >= 3:
                        diff = float(np.mean(q4_actual) - np.mean(q1_actual))
                        diff_pct = diff / np.mean(q1_actual) * 100
                        _, p_mw = mannwhitneyu(q4_actual, q1_actual, alternative='two-sided')
                        band_results.append({
                            'km_band': bi,
                            'n': n_band,
                            'q4_mean': round(float(np.mean(q4_actual)), 3),
                            'q1_mean': round(float(np.mean(q1_actual)), 3),
                            'diff_pct': round(float(diff_pct), 2),
                            'p_value': round(float(p_mw), 6),
                            'status': 'success',
                        })
                    else:
                        band_results.append({'km_band': bi, 'n': n_band, 'status': 'too_few'})
                except:
                    band_results.append({'km_band': bi, 'n': n_band, 'status': 'error'})

            sg_results[target_key] = {
                'n': len(gdf),
                'km_quartiles': [round(float(q), 0) for q in km_q],
                'bands': band_results,
            }

        if sg_results:
            results[sg_name] = sg_results
            for tk, tr in sg_results.items():
                sig_bands = [b for b in tr['bands']
                             if b.get('status') == 'success' and b.get('p_value', 1) < 0.05]
                if sig_bands:
                    print(f"  {sg_name}/{tk}: {len(sig_bands)}/4 bands significant", flush=True)

    return results


# ========================================
# Phase 6: Hidden Health Gap (Group B)
# ========================================

def phase6_hidden_gap(df, outdir):
    """Show health variation in Group B (AV) where BMS SOH is absent."""
    print(f"\n{'='*70}")
    print("PHASE 6: Hidden Health Gap (Group B — No BMS SOH) ★NEW")
    print(f"{'='*70}", flush=True)

    results = {}

    # Group B = AV (Audi/VW)
    av_df = df[df['manufacturer_group'] == 'AV']
    print(f"  Group B (AV): {len(av_df)} vehicles", flush=True)

    for target_key, target_col in HEALTH_TARGETS.items():
        mask = av_df[target_col].notna() & (av_df[target_col] > 0)
        gdf = av_df[mask]
        if len(gdf) < 10:
            continue

        y = gdf[target_col].values
        iqr = float(np.percentile(y, 75) - np.percentile(y, 25))
        total_range = float(y.max() - y.min())
        cv = float(np.std(y) / np.mean(y) * 100)

        # Percentile spread
        p10, p25, p50, p75, p90 = [float(np.percentile(y, p)) for p in [10,25,50,75,90]]
        spread_p10_p90 = (p90 - p10) / p50 * 100

        results[target_key] = {
            'n': len(gdf),
            'median': round(p50, 4),
            'iqr': round(iqr, 4),
            'cv_pct': round(cv, 2),
            'spread_p10_p90_pct': round(float(spread_p10_p90), 2),
            'p10': round(p10, 4),
            'p25': round(p25, 4),
            'p50': round(p50, 4),
            'p75': round(p75, 4),
            'p90': round(p90, 4),
        }
        print(f"  {target_key}: n={len(gdf)}, median={p50:.4f}, "
              f"IQR={iqr:.4f}, CV={cv:.1f}%, P10-P90={spread_p10_p90:.1f}%", flush=True)

    # Compare with Group A (HK) to contextualize
    hk_df = df[df['manufacturer_group'] == 'HK']
    print(f"\n  Reference — Group A (HK): {len(hk_df)} vehicles", flush=True)

    comparison = {}
    for target_key, target_col in HEALTH_TARGETS.items():
        mask_av = av_df[target_col].notna() & (av_df[target_col] > 0)
        mask_hk = hk_df[target_col].notna() & (hk_df[target_col] > 0)

        y_av = av_df[mask_av][target_col].values
        y_hk = hk_df[mask_hk][target_col].values

        if len(y_av) >= 5 and len(y_hk) >= 5:
            cv_av = float(np.std(y_av) / np.mean(y_av) * 100)
            cv_hk = float(np.std(y_hk) / np.mean(y_hk) * 100)
            comparison[target_key] = {
                'cv_av': round(cv_av, 2),
                'cv_hk': round(cv_hk, 2),
                'n_av': len(y_av),
                'n_hk': len(y_hk),
            }
            print(f"  {target_key}: AV CV={cv_av:.1f}% (n={len(y_av)}) vs "
                  f"HK CV={cv_hk:.1f}% (n={len(y_hk)})", flush=True)

    return {'group_b_variation': results, 'av_vs_hk_comparison': comparison}


# ========================================
# Phase 7: Independent indicator cross-validation
# ========================================

def phase7_cross_validation(df, outdir):
    """Spearman correlation between independent health indicators."""
    print(f"\n{'='*70}")
    print("PHASE 7: Independent Indicator Cross-Validation")
    print(f"{'='*70}", flush=True)

    results = {}
    indicator_pairs = [
        ('dcir_standard_median', 'dq_median'),
        ('dcir_standard_median', 'kwh_per_soc_median'),
        ('dcir_standard_median', 'thermal_imp_median'),
        ('dcir_standard_median', 'cell_v_std'),
        ('dq_median', 'kwh_per_soc_median'),
        ('dq_median', 'thermal_imp_median'),
        ('kwh_per_soc_median', 'thermal_imp_median'),
    ]

    subgroups = df['analysis_subgroup'].value_counts()

    for sg_name in subgroups.index:
        sg_df = df[df['analysis_subgroup'] == sg_name]
        if len(sg_df) < MIN_N_WDF:
            continue

        sg_results = []
        for col1, col2 in indicator_pairs:
            mask = (sg_df[col1].notna() & (sg_df[col1] > 0) &
                    sg_df[col2].notna() & (sg_df[col2] > 0))
            gdf = sg_df[mask]

            if len(gdf) < 10:
                continue

            rho, pval = spearmanr(gdf[col1].values, gdf[col2].values)
            sg_results.append({
                'indicator1': col1,
                'indicator2': col2,
                'n': len(gdf),
                'spearman_rho': round(float(rho), 4),
                'p_value': round(float(pval), 6),
            })

        if sg_results:
            results[sg_name] = sg_results
            sig = [r for r in sg_results if r['p_value'] < 0.05]
            print(f"  {sg_name}: {len(sig)}/{len(sg_results)} significant pairs", flush=True)
            for r in sig:
                print(f"    {r['indicator1']} ↔ {r['indicator2']}: "
                      f"ρ={r['spearman_rho']:.3f} (p={r['p_value']:.4f})", flush=True)

    return results


# ========================================
# Phase 8: BMS SOH concordance (Group A)
# ========================================

def phase8_bms_concordance(df, outdir):
    """Compare BMS SOH with independent health indicators (Group A only)."""
    print(f"\n{'='*70}")
    print("PHASE 8: BMS SOH Concordance (Group A only)")
    print(f"{'='*70}", flush=True)

    results = {}

    # Only HK group with BMS SOH
    hk_df = df[(df['manufacturer_group'] == 'HK') & df['bms_soh'].notna()]
    print(f"  Group A with BMS SOH: {len(hk_df)}", flush=True)

    subgroups = hk_df['analysis_subgroup'].value_counts()

    for sg_name in subgroups.index:
        sg_df = hk_df[hk_df['analysis_subgroup'] == sg_name]
        if len(sg_df) < 10:
            continue

        bms = sg_df['bms_soh'].values
        sg_results = {'n': len(sg_df), 'bms_soh_dist': {}}

        # BMS SOH distribution
        for soh_val in range(100, 84, -1):
            n = int(np.sum(bms == soh_val))
            if n > 0:
                sg_results['bms_soh_dist'][str(soh_val)] = n

        # Correlate BMS SOH with each indicator
        for target_key, target_col in HEALTH_TARGETS.items():
            mask = sg_df[target_col].notna() & (sg_df[target_col] > 0)
            gdf = sg_df[mask]
            if len(gdf) < 10:
                continue

            bms_vals = gdf['bms_soh'].values
            y = gdf[target_col].values
            rho, pval = spearmanr(bms_vals, y)

            # SOH=100 hidden spread
            soh100 = gdf[gdf['bms_soh'] == 100]
            soh100_spread = None
            if len(soh100) >= 5:
                y100 = soh100[target_col].values
                iqr100 = float(np.percentile(y100, 75) - np.percentile(y100, 25))
                cv100 = float(np.std(y100) / np.mean(y100) * 100)
                soh100_spread = {
                    'n': len(soh100),
                    'iqr': round(iqr100, 4),
                    'cv_pct': round(cv100, 2),
                }

            sg_results[target_key] = {
                'n': len(gdf),
                'rho_bms': round(float(rho), 4),
                'p_bms': round(float(pval), 6),
                'soh100_spread': soh100_spread,
            }

            sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else 'ns'
            spread_str = f"SOH=100 CV={soh100_spread['cv_pct']}%" if soh100_spread else ''
            print(f"  {sg_name}/{target_key}: ρ={rho:.3f}({sig}) "
                  f"n={len(gdf)} {spread_str}", flush=True)

        results[sg_name] = sg_results

    return results


# ========================================
# Figure generation
# ========================================

def generate_figures(df, all_results, outdir):
    """Generate key publication figures."""
    os.makedirs(outdir, exist_ok=True)

    # Figure 1: WDF comparison across subgroups (for DCIR)
    phase1 = all_results.get('phase1_wdf', {})
    sg_with_dcir = [(sg, d['dcir']) for sg, d in phase1.items()
                    if 'dcir' in d and d['dcir'].get('weights')]

    if sg_with_dcir:
        n_panels = min(len(sg_with_dcir), 6)
        fig, axes = plt.subplots(n_panels, 1, figsize=(14, 4*n_panels))
        if n_panels == 1:
            axes = [axes]

        for idx, (sg_name, wdf_data) in enumerate(sg_with_dcir[:n_panels]):
            ax = axes[idx]
            weights = wdf_data['weights']
            x = np.arange(20)
            colors = ['#e74c3c' if w > 0 else '#2ecc71' for w in weights]
            ax.bar(x, weights, color=colors, edgecolor='black', linewidth=0.5)
            ax.set_xticks(x)
            ax.set_xticklabels(BIN_LABELS, rotation=45, ha='right', fontsize=7)
            ax.axhline(y=0, color='black', linewidth=0.5)
            ax.set_title(f'{sg_name} (n={wdf_data["n"]}, CV R²={wdf_data["cv_r2"]})')
            ax.axvline(9.5, color='gray', linestyle='--', linewidth=0.5)
            ax.axvline(14.5, color='gray', linestyle='--', linewidth=0.5)

        plt.tight_layout()
        plt.savefig(os.path.join(outdir, 'fig1_wdf_comparison.png'))
        plt.close()
        print(f"  Saved fig1_wdf_comparison.png", flush=True)

    # Figure 2: Cross-manufacturer pattern
    phase3 = all_results.get('phase3_cross_manufacturer', [])
    cross_mfg = [r for r in phase3 if r.get('cross_manufacturer')]
    if cross_mfg:
        fig, ax = plt.subplots(figsize=(10, 6))
        targets = sorted(set(r['target'] for r in cross_mfg))
        for ti, target in enumerate(targets):
            entries = [r for r in cross_mfg if r['target'] == target]
            rhos = [r['spearman_rho'] for r in entries]
            labels = [f"{r['sg1']}\n↔\n{r['sg2']}" for r in entries]
            x_pos = [ti * (len(entries)+1) + j for j in range(len(entries))]
            colors = ['#2196F3' if r['p_value'] < 0.05 else '#cccccc' for r in entries]
            ax.bar(x_pos, rhos, color=colors, edgecolor='black', linewidth=0.5)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(labels, fontsize=6)

        ax.set_ylabel('Spearman ρ')
        ax.set_title('Cross-Manufacturer WDF Pattern Correlation')
        ax.axhline(y=0, color='black', linewidth=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, 'fig2_cross_manufacturer.png'))
        plt.close()
        print(f"  Saved fig2_cross_manufacturer.png", flush=True)

    # Figure 3: Hidden Health Gap (Group B)
    phase6 = all_results.get('phase6_hidden_gap', {})
    gap_data = phase6.get('group_b_variation', {})
    if gap_data:
        indicators = list(gap_data.keys())
        fig, axes = plt.subplots(1, len(indicators), figsize=(5*len(indicators), 5))
        if len(indicators) == 1:
            axes = [axes]

        for idx, (ind, data) in enumerate(gap_data.items()):
            ax = axes[idx]
            percentiles = [data['p10'], data['p25'], data['p50'], data['p75'], data['p90']]
            ax.boxplot([[data['p10'], data['p25'], data['p50'], data['p75'], data['p90']]],
                       vert=True, widths=0.5)
            ax.set_title(f'Group B: {ind}\n(n={data["n"]}, CV={data["cv_pct"]:.1f}%)')
            ax.set_ylabel(ind)

        plt.suptitle('Hidden Health Gap — AV Group (No BMS SOH Available)')
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, 'fig3_hidden_gap.png'))
        plt.close()
        print(f"  Saved fig3_hidden_gap.png", flush=True)

    # Figure 4: Backward compatibility check (v10 HK vs v7)
    # Plot hierarchical R² for HK subgroups
    phase2 = all_results.get('phase2_hierarchical', {})
    hk_subgroups = [sg for sg in phase2 if sg.startswith(('EV6', 'IONIQ5', 'Niro', 'Commercial'))]
    if hk_subgroups:
        fig, ax = plt.subplots(figsize=(12, 5))
        x = np.arange(len(hk_subgroups))
        w = 0.25

        for ti, target_key in enumerate(['dcir', 'kwh_per_soc', 'dq']):
            vals = []
            for sg in hk_subgroups:
                r = phase2.get(sg, {}).get(target_key, {})
                vals.append(r.get('partial_wdf_r2', 0) or 0)
            ax.bar(x + ti*w, vals, w, label=target_key)

        ax.set_xticks(x + w)
        ax.set_xticklabels(hk_subgroups, rotation=30, ha='right')
        ax.set_ylabel('Partial WDF CV R²')
        ax.set_title('v10 Hierarchical R² — HK Subgroups (Backward Compatibility)')
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, 'fig4_hierarchical_r2.png'))
        plt.close()
        print(f"  Saved fig4_hierarchical_r2.png", flush=True)


# ========================================
# Main
# ========================================

def main():
    parser = argparse.ArgumentParser(description='v10 multi-manufacturer analysis')
    parser.add_argument('--data', default='data/v10_merged.csv')
    parser.add_argument('--outdir', default='figures_v10')
    parser.add_argument('--results', default='data/v10_results.json')
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Load data
    print(f"Loading {args.data}...", flush=True)
    df = pd.read_csv(args.data)
    for c in df.columns:
        if c not in ('vehicle_id', 'manufacturer', 'manufacturer_group',
                     'model_group_orig', 'model_name', 'spec_id',
                     'analysis_subgroup', 'first_ts', 'last_ts'):
            df[c] = pd.to_numeric(df[c], errors='coerce')

    print(f"Total: {len(df)} vehicles", flush=True)
    print(f"Manufacturer groups: {df['manufacturer_group'].value_counts().to_dict()}", flush=True)
    print(f"Analysis subgroups: {df['analysis_subgroup'].value_counts().to_dict()}", flush=True)

    all_results = {}

    # Phase 1
    all_results['phase1_wdf'] = phase1_wdf(df, args.outdir)

    # Phase 2
    all_results['phase2_hierarchical'] = phase2_hierarchical(df, args.outdir)

    # Phase 3
    all_results['phase3_cross_manufacturer'] = phase3_cross_manufacturer(
        df, all_results['phase1_wdf'], args.outdir)

    # Phase 4
    all_results['phase4_dose_response'] = phase4_dose_response(df, args.outdir)

    # Phase 5
    all_results['phase5_same_km_band'] = phase5_same_km_band(df, args.outdir)

    # Phase 6
    all_results['phase6_hidden_gap'] = phase6_hidden_gap(df, args.outdir)

    # Phase 7
    all_results['phase7_cross_validation'] = phase7_cross_validation(df, args.outdir)

    # Phase 8
    all_results['phase8_bms_concordance'] = phase8_bms_concordance(df, args.outdir)

    # Generate figures
    print(f"\n{'='*70}")
    print("Generating figures...")
    print(f"{'='*70}", flush=True)
    generate_figures(df, all_results, args.outdir)

    # Save results
    with open(args.results, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {args.results}", flush=True)

    # Summary
    print(f"\n{'='*70}")
    print("v10 ANALYSIS SUMMARY")
    print(f"{'='*70}")
    print(f"Vehicles: {len(df)}")
    print(f"Subgroups analyzed: {len(all_results['phase1_wdf'])}")

    # Cross-manufacturer highlights
    cross = all_results.get('phase3_cross_manufacturer', [])
    cross_sig = [r for r in cross if r.get('cross_manufacturer') and r.get('p_value', 1) < 0.05]
    print(f"Cross-manufacturer significant pairs: {len(cross_sig)}")

    # Hidden gap
    gap = all_results.get('phase6_hidden_gap', {}).get('group_b_variation', {})
    if gap:
        for k, v in gap.items():
            print(f"  Group B {k}: CV={v['cv_pct']}% (n={v['n']})")

    print("\nDone.")


if __name__ == '__main__':
    main()
