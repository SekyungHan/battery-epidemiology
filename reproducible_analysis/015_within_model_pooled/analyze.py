#!/usr/bin/env python3
"""
015: Within-Model Pooled PCA-5 Analysis
========================================
Fig 4 (WDF usage patterns) and Fig 7 (peak_v universal marker) 재계산.

방법론:
- 각 vehicle model 내에서 PCA-5 + LOOCV → 예측값 수집
- 서브그룹 내 모든 모델의 예측값을 풀링 → 하나의 R² 계산
- 상관계수: 모델별 Spearman ρ → Fisher z 변환 후 풀링

이전 분석과 차이:
- 004: 서브그룹 단위 Ridge CV → 모델 이질성 무시
- 005/006: 서브그룹 단위 분석 → 셀 화학/스펙 차이 무시
- 015: 모델 단위 분석 → 풀링 → Simpson's paradox 방지
"""

import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut
import os
import warnings
warnings.filterwarnings('ignore')

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.path.dirname(os.path.dirname(BASE))
ANALYSES = os.path.join(PROJECT_ROOT, 'analyses')
DATA_000 = os.path.join(ANALYSES, '000_0218_dataset_construction', 'data')
DATA_005 = os.path.join(ANALYSES, '005_0225_dqdv_peak_universal_marker', 'data')
OUT_DIR = os.path.join(BASE, 'data')

STD_ORDER = ['MEB_96S', 'EV6_platform', 'Commercial_90S', 'Niro_Kona_98S', 'IONIQ5']

BIN_COLS = [f'soc_bin_{i}' for i in range(10)] + \
           [f'temp_bin_{i}' for i in range(5)] + \
           [f'crate_bin_{i}' for i in range(5)]


def load_data():
    """battery_epidemiology_anonymized.csv + dQ features 로드."""
    merged = pd.read_csv(os.path.join(DATA_000, 'battery_epidemiology_anonymized.csv'))
    
    # dQ features
    dq_path = os.path.join(DATA_005, 'dq_features.json')
    with open(dq_path) as f:
        dq_raw = json.load(f)
    
    dq_df = pd.DataFrame([
        {'vehicle_id': k, 'peak_v': v['peak_v'], 'session_dqdv': v.get('session_dqdv'),
         'mean_mid': v.get('mean_mid'), 'ratio_mid_hi': v.get('ratio_mid_hi')}
        for k, v in dq_raw.items() if v.get('peak_v') is not None
    ])
    
    merged = merged.merge(dq_df, on='vehicle_id', how='left')
    return merged


def within_model_pooled_loocv(df, feature_cols, target_col, n_pca=5, min_model_n=5):
    """
    모델별 PCA-5 + LOOCV → 풀링 R².
    
    각 모델에서:
    1. bins → PCA-5 변환
    2. LOOCV로 Ridge 예측
    3. (actual, predicted) 쌍 수집
    
    모든 모델의 쌍을 합쳐서 하나의 R² 계산.
    """
    all_actual = []
    all_pred = []
    model_details = {}
    
    for model, grp in df.groupby('model_name'):
        sub = grp.dropna(subset=feature_cols + [target_col])
        if len(sub) < max(min_model_n, n_pca + 2):
            continue
        
        X = sub[feature_cols].values
        y = sub[target_col].values
        
        # PCA
        n_comp = min(n_pca, X.shape[1], X.shape[0] - 1)
        scaler = StandardScaler()
        X_std = scaler.fit_transform(X)
        pca = PCA(n_components=n_comp)
        X_pca = pca.fit_transform(X_std)
        
        # LOOCV
        loo = LeaveOneOut()
        preds = np.zeros(len(y))
        for train_idx, test_idx in loo.split(X_pca):
            ridge = Ridge(alpha=1.0)
            ridge.fit(X_pca[train_idx], y[train_idx])
            preds[test_idx] = ridge.predict(X_pca[test_idx])
        
        all_actual.extend(y)
        all_pred.extend(preds)
        
        # Per-model R²
        ss_res = np.sum((y - preds)**2)
        ss_tot = np.sum((y - y.mean())**2)
        model_r2 = 1 - ss_res/ss_tot if ss_tot > 0 else 0
        model_details[model] = {'n': len(sub), 'r2': round(model_r2, 4)}
    
    if not all_actual:
        return {'pooled_r2': None, 'n': 0, 'models': {}}
    
    all_actual = np.array(all_actual)
    all_pred = np.array(all_pred)
    
    ss_res = np.sum((all_actual - all_pred)**2)
    ss_tot = np.sum((all_actual - all_actual.mean())**2)
    pooled_r2 = 1 - ss_res/ss_tot if ss_tot > 0 else 0
    
    return {
        'pooled_r2': round(pooled_r2, 4),
        'n': len(all_actual),
        'n_models': len(model_details),
        'models': model_details
    }


def within_model_pooled_correlation(df, x_col, y_col, min_model_n=8):
    """
    모델별 Spearman ρ → Fisher z 변환 → 가중 풀링.
    """
    model_results = []
    
    for model, grp in df.groupby('model_name'):
        sub = grp.dropna(subset=[x_col, y_col])
        if len(sub) < min_model_n:
            continue
        
        rho, p = stats.spearmanr(sub[x_col], sub[y_col])
        if np.isnan(rho):
            continue
        
        model_results.append({
            'model': model,
            'n': len(sub),
            'rho': rho,
            'p': p
        })
    
    if not model_results:
        return {'pooled_rho': None, 'n': 0, 'models': []}
    
    # Fisher z pooling
    zs = []
    ws = []
    for r in model_results:
        z = np.arctanh(np.clip(r['rho'], -0.999, 0.999))
        w = r['n'] - 3
        if w > 0:
            zs.append(z)
            ws.append(w)
    
    if not ws:
        return {'pooled_rho': None, 'n': 0, 'models': model_results}
    
    z_pooled = np.average(zs, weights=ws)
    rho_pooled = np.tanh(z_pooled)
    
    # Pooled SE and p-value
    se_z = 1 / np.sqrt(sum(ws))
    z_test = z_pooled / se_z
    p_pooled = 2 * (1 - stats.norm.cdf(abs(z_test)))
    
    total_n = sum(r['n'] for r in model_results)
    
    return {
        'pooled_rho': round(rho_pooled, 4),
        'pooled_p': float(p_pooled),
        'n': total_n,
        'n_models': len(model_results),
        'models': model_results
    }


def hierarchical_decomposition(df, bin_cols, target_col, n_pca=5, min_model_n=5):
    """
    Hierarchical R² decomposition (within-model pooled):
    1. km_only: max_mileage → target
    2. wdf: bins(PCA-5) → target
    3. combined: km + bins(PCA-5) → target
    4. partial_wdf = combined - km_only
    """
    results = {}
    
    for label, feat_cols in [
        ('km_only', ['max_mileage']),
        ('wdf', bin_cols),
        ('combined', ['max_mileage'] + bin_cols)
    ]:
        all_actual = []
        all_pred = []
        
        for model, grp in df.groupby('model_name'):
            sub = grp.dropna(subset=feat_cols + [target_col])
            if len(sub) < max(min_model_n, 4):
                continue
            
            X = sub[feat_cols].values
            y = sub[target_col].values
            
            # For km_only, no PCA needed (1 feature)
            if label == 'km_only':
                X_use = StandardScaler().fit_transform(X)
            else:
                n_comp = min(n_pca, X.shape[1], X.shape[0] - 1)
                scaler = StandardScaler()
                X_std = scaler.fit_transform(X)
                pca = PCA(n_components=n_comp)
                X_use = pca.fit_transform(X_std)
            
            loo = LeaveOneOut()
            preds = np.zeros(len(y))
            for train_idx, test_idx in loo.split(X_use):
                ridge = Ridge(alpha=1.0)
                ridge.fit(X_use[train_idx], y[train_idx])
                preds[test_idx] = ridge.predict(X_use[test_idx])
            
            all_actual.extend(y)
            all_pred.extend(preds)
        
        if all_actual:
            a = np.array(all_actual)
            p = np.array(all_pred)
            ss_res = np.sum((a - p)**2)
            ss_tot = np.sum((a - a.mean())**2)
            r2 = 1 - ss_res/ss_tot if ss_tot > 0 else 0
        else:
            r2 = 0
        
        results[label] = round(r2, 4)
    
    results['partial_wdf'] = round(results['combined'] - results['km_only'], 4)
    return results


def compute_fig4(merged):
    """Fig 4: WDF Usage Patterns (within-model pooled PCA-5)."""
    print("=== Fig 4: WDF Usage Patterns ===")
    
    results = {'panel_a': {}, 'panel_b': {}}
    
    for sg in STD_ORDER:
        sub = merged[merged['analysis_subgroup'] == sg].copy()
        if len(sub) < 10:
            continue
        
        print(f"\n--- {sg} (n={len(sub)}) ---")
        
        # Panel A: bins → kWh R²
        r = within_model_pooled_loocv(sub, BIN_COLS, 'kwh_per_soc_median')
        results['panel_a'][sg] = r
        print(f"  Panel A - bins→kWh: R²={r['pooled_r2']}, n={r['n']}, models={r['n_models']}")
        
        # Panel B: Hierarchical
        h = hierarchical_decomposition(sub, BIN_COLS, 'kwh_per_soc_median')
        results['panel_b'][sg] = h
        print(f"  Panel B - km={h['km_only']}, wdf={h['wdf']}, combined={h['combined']}, partial={h['partial_wdf']}")
    
    return results


def compute_fig7(merged):
    """Fig 7: peak_v Universal Marker (within-model pooled)."""
    print("\n=== Fig 7: peak_v Universal Marker ===")
    
    # dQ subset: vehicles with peak_v
    dq_sub = merged.dropna(subset=['peak_v']).copy()
    dq_sub = dq_sub[dq_sub['analysis_subgroup'].isin(STD_ORDER)]
    print(f"dQ subset: {len(dq_sub)} vehicles")
    
    results = {'panel_a': {}, 'panel_b': {}, 'panel_c': {}}
    
    for sg in STD_ORDER:
        sub = dq_sub[dq_sub['analysis_subgroup'] == sg].copy()
        if len(sub) < 8:
            continue
        
        print(f"\n--- {sg} (n={len(sub)}) ---")
        
        # Panel A: peak_v ↔ kWh within-model pooled Spearman ρ
        corr = within_model_pooled_correlation(sub, 'peak_v', 'kwh_per_soc_median')
        results['panel_a'][sg] = corr
        print(f"  Panel A - pooled ρ={corr['pooled_rho']}, p={corr.get('pooled_p','N/A')}, n={corr['n']}")
        
        # Panel B: bins→kWh R² (dQ subset)
        r_kwh = within_model_pooled_loocv(sub, BIN_COLS, 'kwh_per_soc_median')
        
        # bins→peak_v R² (dQ subset)
        r_pv = within_model_pooled_loocv(sub, BIN_COLS, 'peak_v')
        
        results['panel_b'][sg] = {
            'bins_to_kwh': r_kwh,
            'bins_to_peak_v': r_pv
        }
        print(f"  Panel B - bins→kWh R²={r_kwh['pooled_r2']}, bins→peak_v R²={r_pv['pooled_r2']}")
        
        # Panel C: Augmented WDF
        # bins only → kWh (already computed above)
        bins_r2 = r_kwh['pooled_r2'] if r_kwh['pooled_r2'] is not None else 0
        
        # bins + peak_v → kWh
        aug_cols = BIN_COLS + ['peak_v']
        r_aug = within_model_pooled_loocv(sub, aug_cols, 'kwh_per_soc_median')
        aug_r2 = r_aug['pooled_r2'] if r_aug['pooled_r2'] is not None else 0
        
        delta = round(aug_r2 - bins_r2, 4)
        
        results['panel_c'][sg] = {
            'bins_only_r2': bins_r2,
            'augmented_r2': aug_r2,
            'delta': delta,
            'n': r_aug['n']
        }
        print(f"  Panel C - bins={bins_r2}, aug={aug_r2}, delta={delta:+.4f}")
    
    return results


def main():
    print("Loading data...")
    merged = load_data()
    print(f"Total: {len(merged)} vehicles, {merged['peak_v'].notna().sum()} with peak_v")
    
    fig4 = compute_fig4(merged)
    fig7 = compute_fig7(merged)
    
    results = {
        'method': 'within_model_pooled_pca5_loocv',
        'description': 'Within-model PCA-5 + LOOCV, pooled across models. Correlation via Fisher z.',
        'fig4': fig4,
        'fig7': fig7
    }
    
    out_path = os.path.join(OUT_DIR, 'results.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\nResults saved to {out_path}")
    
    # Summary table
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    print("\nFig 4a: bins→kWh R² (full dataset, within-model pooled)")
    for sg in STD_ORDER:
        if sg in fig4['panel_a']:
            r = fig4['panel_a'][sg]
            print(f"  {sg:20s}: R²={r['pooled_r2']:.3f} (n={r['n']}, {r['n_models']} models)")
    
    print("\nFig 4b: Hierarchical R² (within-model pooled)")
    for sg in STD_ORDER:
        if sg in fig4['panel_b']:
            h = fig4['panel_b'][sg]
            print(f"  {sg:20s}: km={h['km_only']:.3f}, wdf={h['wdf']:.3f}, combined={h['combined']:.3f}, partial={h['partial_wdf']:+.3f}")
    
    print("\nFig 7a: peak_v ↔ kWh pooled ρ")
    for sg in STD_ORDER:
        if sg in fig7['panel_a']:
            c = fig7['panel_a'][sg]
            sig = '***' if c.get('pooled_p', 1) < 0.001 else ('**' if c.get('pooled_p', 1) < 0.01 else ('*' if c.get('pooled_p', 1) < 0.05 else 'ns'))
            print(f"  {sg:20s}: ρ={c['pooled_rho']:.3f} {sig} (n={c['n']}, {c['n_models']} models)")
    
    print("\nFig 7b: bins→target R² (dQ subset)")
    for sg in STD_ORDER:
        if sg in fig7['panel_b']:
            b = fig7['panel_b'][sg]
            print(f"  {sg:20s}: →kWh={b['bins_to_kwh']['pooled_r2']:.3f}, →peak_v={b['bins_to_peak_v']['pooled_r2']:.3f}")
    
    print("\nFig 7c: Augmented WDF delta")
    for sg in STD_ORDER:
        if sg in fig7['panel_c']:
            c = fig7['panel_c'][sg]
            print(f"  {sg:20s}: bins={c['bins_only_r2']:.3f}, aug={c['augmented_r2']:.3f}, Δ={c['delta']:+.3f}")


if __name__ == '__main__':
    main()
