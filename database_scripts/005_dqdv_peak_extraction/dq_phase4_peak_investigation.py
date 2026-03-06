#!/usr/bin/env python3
"""
Phase 4: Deep investigation of best dQ features.
- 4a: peak_v + mean_mid combination
- 4b: peak_v shift vs degradation mechanism understanding
- 4c: Per-subgroup optimized feature selection
- 4d: dQ/dV features vs kWh/%SOC correlation (are they measuring same thing?)
- 4e: Combined dQ feature as single health score
- 4f: dQ/dV features directly as multi-feature WDF (not just single target)
"""
import pickle, csv, json, numpy as np, time
from collections import defaultdict
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
from scipy.stats import spearmanr, pearsonr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

t0 = time.time()

# === Data loading ===
print("Loading data...", flush=True)
# NOTE: dq_profiles_cache.pkl was lost when battery_paper/ was archived.
# To regenerate: extract slow-charge CC profiles from TimescaleDB.
# Each entry: {vehicle_id: [{v: [voltages], q: [charges]}, ...]}.
with open('../data/005_0225_dqdv_peak_universal_marker/data/dq_profiles_cache.pkl', 'rb') as f:
    all_profiles = pickle.load(f)

vehicles = {}
with open('../data/000_0218_dataset_construction/data/v10_profiles.csv') as f:
    for row in csv.DictReader(f):
        vehicles[row['vehicle_id']] = row['analysis_subgroup']

SUBGROUPS = ['MEB_96S', 'EV6_platform', 'Commercial_90S',
             'Niro_Kona_98S', 'IONIQ5', 'HK_96S']
ALL_BINS = [f'soc_bin_{i}' for i in range(10)] + \
           [f'temp_bin_{i}' for i in range(5)] + \
           [f'crate_bin_{i}' for i in range(5)]
df = pd.read_csv('../data/000_0218_dataset_construction/data/v10_merged.csv')

# === Common functions ===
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
    sc = StandardScaler()
    Xs = sc.fit_transform(X)
    cov = np.cov(Xs, rowvar=False)
    ev, ec = np.linalg.eigh(cov)
    idx = np.argsort(ev)[::-1]
    n_comp = min(n_comp, len(ev))
    ld = ec[:, idx][:, :n_comp] * np.sqrt(ev[idx][:n_comp])
    rot, _ = varimax(ld)
    inv = np.linalg.pinv(rot.T @ rot)
    fs = Xs @ rot @ inv
    reg = LinearRegression().fit(fs, y)
    return {'r2': float(r2_score(y, reg.predict(fs))),
            'rot': rot, 'reg': reg, 'sc': sc}

def cv_wdf(X, y, n_comp=4):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = []
    for tri, tei in kf.split(X):
        try:
            r = run_wdf(X[tri], y[tri], n_comp)
            Xte = r['sc'].transform(X[tei])
            inv = np.linalg.pinv(r['rot'].T @ r['rot'])
            fst = Xte @ r['rot'] @ inv
            scores.append(float(r2_score(y[tei], r['reg'].predict(fst))))
        except:
            pass
    return float(np.mean(scores)) if scores else None

def wdf_test(dq_values, sg_name, df_ref):
    sg_df = df_ref[df_ref['analysis_subgroup'] == sg_name].copy()
    sg_df['target'] = sg_df['vehicle_id'].map(dq_values)
    gdf = sg_df[sg_df['target'].notna()].dropna(subset=ALL_BINS)
    if len(gdf) < 25:
        return None
    X = gdf[ALL_BINS].fillna(0).values
    y = gdf['target'].values
    y_cv = float(np.std(y) / np.mean(y) * 100) if abs(np.mean(y)) > 1e-10 else 0
    try:
        r = run_wdf(X, y)
        cv = cv_wdf(X, y)
        return {'n': len(gdf), 'r2': round(r['r2'], 4),
                'cv_r2': round(cv, 4) if cv else None, 'y_cv': round(y_cv, 1)}
    except:
        return None

def compute_dqdv_curve(v, q, v_step=0.005):
    if len(v) < 10 or v[-1] - v[0] < 0.05:
        return None, None
    v_grid = np.arange(v[0] + 0.01, v[-1] - 0.01, v_step)
    if len(v_grid) < 10:
        return None, None
    try:
        f = interp1d(v, q, kind='linear')
        q_grid = f(v_grid)
    except:
        return None, None
    dqdv = np.diff(q_grid) / np.diff(v_grid)
    v_mid = (v_grid[:-1] + v_grid[1:]) / 2
    win = min(11, len(dqdv) - 1)
    if win < 5:
        return v_mid, dqdv
    if win % 2 == 0:
        win -= 1
    try:
        dqdv_smooth = savgol_filter(dqdv, win, 2)
    except:
        dqdv_smooth = dqdv
    return v_mid, dqdv_smooth


# === Extract all dQ/dV features per vehicle ===
print("Extracting dQ/dV features for all vehicles...", flush=True)

veh_features = {}  # cid -> {feature_name: median_value}

for sg in SUBGROUPS:
    sg_cids = [c for c, s in vehicles.items() if s == sg and c in all_profiles and all_profiles[c]]

    for cid in sg_cids:
        feat_lists = defaultdict(list)

        for p in all_profiles[cid]:
            v_mid, dqdv = compute_dqdv_curve(p['v'], p['q'])
            if v_mid is None:
                continue

            # Peak position and height
            peak_idx = np.argmax(dqdv)
            feat_lists['peak_v'].append(float(v_mid[peak_idx]))
            feat_lists['peak_h'].append(float(dqdv[peak_idx]))

            # Mean dQ/dV at various bands
            for v_lo, v_hi, label in [(3.5, 3.7, 'band_35_37'),
                                       (3.6, 3.8, 'band_36_38'),
                                       (3.65, 3.75, 'band_365_375'),
                                       (3.7, 3.9, 'band_37_39'),
                                       (3.8, 4.0, 'band_38_40')]:
                mask = (v_mid >= v_lo) & (v_mid <= v_hi)
                if mask.sum() >= 3:
                    feat_lists[f'mean_{label}'].append(float(np.mean(dqdv[mask])))

            # Ratio: mid/high
            mask_mid = (v_mid >= 3.6) & (v_mid <= 3.8)
            mask_hi = (v_mid >= 3.8) & (v_mid <= 4.0)
            if mask_mid.sum() >= 3 and mask_hi.sum() >= 3:
                m_mid = float(np.mean(dqdv[mask_mid]))
                m_hi = float(np.mean(dqdv[mask_hi]))
                if m_hi > 0.1:
                    feat_lists['ratio_mid_hi'].append(m_mid / m_hi)

            # Session-level total dQ/dV
            total_dq = p['q'][-1] - p['q'][0]
            total_dv = p['v'][-1] - p['v'][0]
            if total_dv > 0.02:
                feat_lists['session_dqdv'].append(total_dq / total_dv)

        # Median per feature
        veh_feat = {}
        for fname, vals in feat_lists.items():
            if len(vals) >= 3:
                veh_feat[fname] = float(np.median(vals))
        if veh_feat:
            veh_features[cid] = veh_feat

print(f"  {len(veh_features)} vehicles with features", flush=True)


# ===================================================================
# PHASE 4a: peak_v + mean_mid combination
# ===================================================================
print("\n" + "=" * 80, flush=True)
print("PHASE 4a: Combining peak_v + mean_mid into single score", flush=True)
print("=" * 80, flush=True)

for sg in SUBGROUPS:
    sg_df = df[df['analysis_subgroup'] == sg].copy()
    sg_cids_with_feat = [c for c in sg_df['vehicle_id'] if c in veh_features]

    # Get individual features
    peak_v_vals = {c: veh_features[c]['peak_v'] for c in sg_cids_with_feat
                   if 'peak_v' in veh_features[c]}
    mean_mid_vals = {c: veh_features[c].get('mean_band_36_38') for c in sg_cids_with_feat
                     if veh_features[c].get('mean_band_36_38') is not None}

    # Common vehicles with both features
    common = set(peak_v_vals.keys()) & set(mean_mid_vals.keys())
    if len(common) < 25:
        print(f"  {sg}: only {len(common)} with both, skip", flush=True)
        continue

    cids = sorted(common)
    pv = np.array([peak_v_vals[c] for c in cids])
    mm = np.array([mean_mid_vals[c] for c in cids])

    # Standardize and combine
    pv_z = (pv - np.mean(pv)) / np.std(pv)
    mm_z = (mm - np.mean(mm)) / np.std(mm)

    # Strategy 1: Simple average
    combined_avg = {cids[i]: float((pv_z[i] + mm_z[i]) / 2) for i in range(len(cids))}
    r_avg = wdf_test(combined_avg, sg, df)

    # Strategy 2: Weighted by individual CV_R2
    # Get individual results for weighting
    r_pv = wdf_test(peak_v_vals, sg, df)
    r_mm = wdf_test(mean_mid_vals, sg, df)

    pv_weight = max(0, r_pv['cv_r2']) if r_pv and r_pv['cv_r2'] else 0
    mm_weight = max(0, r_mm['cv_r2']) if r_mm and r_mm['cv_r2'] else 0
    total_w = pv_weight + mm_weight
    if total_w > 0:
        w_pv = pv_weight / total_w
        w_mm = mm_weight / total_w
    else:
        w_pv = w_mm = 0.5

    combined_wt = {cids[i]: float(w_pv * pv_z[i] + w_mm * mm_z[i]) for i in range(len(cids))}
    r_wt = wdf_test(combined_wt, sg, df)

    # Strategy 3: Ridge regression from both features → kWh/%SOC, predict for all
    sg_kwh = sg_df.set_index('vehicle_id')['kwh_per_soc_median'].to_dict()
    common_kwh = [c for c in cids if c in sg_kwh and sg_kwh[c] and sg_kwh[c] > 0]
    r_ridge = None
    if len(common_kwh) >= 25:
        X_both = np.column_stack([
            np.array([peak_v_vals[c] for c in common_kwh]),
            np.array([mean_mid_vals[c] for c in common_kwh])
        ])
        y_kwh = np.array([sg_kwh[c] for c in common_kwh])
        sc = StandardScaler()
        X_sc = sc.fit_transform(X_both)
        ridge = Ridge(alpha=1.0).fit(X_sc, y_kwh)
        # Predict for all
        X_all = np.column_stack([np.array([peak_v_vals[c] for c in cids]),
                                  np.array([mean_mid_vals[c] for c in cids])])
        pred = ridge.predict(sc.transform(X_all))
        pred_vals = {cids[i]: float(pred[i]) for i in range(len(cids))}
        r_ridge = wdf_test(pred_vals, sg, df)

    print(f"\n  {sg}:", flush=True)
    print(f"    peak_v alone:   CV_R2={r_pv['cv_r2']:.3f}" if r_pv else "    peak_v: N/A", flush=True)
    print(f"    mean_mid alone: CV_R2={r_mm['cv_r2']:.3f}" if r_mm else "    mean_mid: N/A", flush=True)
    print(f"    combined_avg:   CV_R2={r_avg['cv_r2']:.3f}" if r_avg else "    combined_avg: N/A", flush=True)
    print(f"    combined_wt:    CV_R2={r_wt['cv_r2']:.3f}" if r_wt else "    combined_wt: N/A", flush=True)
    print(f"    ridge→kWh:      CV_R2={r_ridge['cv_r2']:.3f}" if r_ridge else "    ridge→kWh: N/A", flush=True)


# ===================================================================
# PHASE 4b: peak_v physical analysis
# ===================================================================
print("\n" + "=" * 80, flush=True)
print("PHASE 4b: peak_v physical analysis — what does peak position measure?", flush=True)
print("=" * 80, flush=True)

for sg in SUBGROUPS:
    sg_df = df[df['analysis_subgroup'] == sg]
    sg_cids = [c for c in sg_df['vehicle_id'] if c in veh_features and 'peak_v' in veh_features[c]]
    if len(sg_cids) < 20:
        continue

    pv = {c: veh_features[c]['peak_v'] for c in sg_cids}

    # Correlation with km
    km_map = sg_df.set_index('vehicle_id')['mileage'].to_dict()
    common_km = [(pv[c], km_map.get(c, 0)) for c in sg_cids if km_map.get(c)]
    if len(common_km) >= 20:
        x_pv = [p[0] for p in common_km]
        x_km = [p[1] for p in common_km]
        rho, p_val = spearmanr(x_pv, x_km)
        print(f"  {sg}: peak_v ↔ km: ρ={rho:.3f}, p={p_val:.4f}", flush=True)

    # Correlation with kWh/%SOC
    kwh_map = sg_df.set_index('vehicle_id')['kwh_per_soc_median'].to_dict()
    common_kwh = [(pv[c], kwh_map[c]) for c in sg_cids
                  if kwh_map.get(c) and kwh_map[c] > 0]
    if len(common_kwh) >= 20:
        x_pv = [p[0] for p in common_kwh]
        x_kwh = [p[1] for p in common_kwh]
        rho, p_val = spearmanr(x_pv, x_kwh)
        print(f"  {sg}: peak_v ↔ kWh/%SOC: ρ={rho:.3f}, p={p_val:.4f}", flush=True)

    # Correlation with DCIR
    dcir_map = sg_df.set_index('vehicle_id')['dcir_median'].to_dict()
    common_dcir = [(pv[c], dcir_map[c]) for c in sg_cids
                   if dcir_map.get(c) and dcir_map[c] > 0]
    if len(common_dcir) >= 20:
        x_pv = [p[0] for p in common_dcir]
        x_dcir = [p[1] for p in common_dcir]
        rho, p_val = spearmanr(x_pv, x_dcir)
        print(f"  {sg}: peak_v ↔ DCIR: ρ={rho:.3f}, p={p_val:.4f}", flush=True)

    # peak_v distribution
    vals = list(pv.values())
    print(f"  {sg}: peak_v range={min(vals):.3f}-{max(vals):.3f}V, "
          f"mean={np.mean(vals):.3f}, std={np.std(vals):.4f}, "
          f"CV={np.std(vals)/np.mean(vals)*100:.2f}%", flush=True)

    # Correlation with mean_mid
    mm = {c: veh_features[c].get('mean_band_36_38') for c in sg_cids}
    common_mm = [(pv[c], mm[c]) for c in sg_cids if mm.get(c) is not None]
    if len(common_mm) >= 20:
        x_pv = [p[0] for p in common_mm]
        x_mm = [p[1] for p in common_mm]
        rho, p_val = spearmanr(x_pv, x_mm)
        print(f"  {sg}: peak_v ↔ mean_mid: ρ={rho:.3f}, p={p_val:.4f}", flush=True)


# ===================================================================
# PHASE 4c: Per-subgroup best single dQ feature
# ===================================================================
print("\n" + "=" * 80, flush=True)
print("PHASE 4c: Per-subgroup optimal single dQ feature", flush=True)
print("=" * 80, flush=True)

FEATURES_TO_TEST = ['peak_v', 'peak_h', 'mean_band_35_37', 'mean_band_36_38',
                     'mean_band_365_375', 'mean_band_37_39', 'mean_band_38_40',
                     'ratio_mid_hi', 'session_dqdv']

phase4c_results = {}
for sg in SUBGROUPS:
    sg_results = {}
    for fname in FEATURES_TO_TEST:
        vals = {c: veh_features[c][fname] for c in veh_features
                if vehicles.get(c) == sg and fname in veh_features[c]}
        r = wdf_test(vals, sg, df)
        if r and r['cv_r2'] is not None:
            sg_results[fname] = r

    phase4c_results[sg] = sg_results
    if sg_results:
        best = max(sg_results, key=lambda k: sg_results[k]['cv_r2'])
        print(f"  {sg}: best={best}, CV_R2={sg_results[best]['cv_r2']:.3f}", flush=True)
        for fname in sorted(sg_results, key=lambda k: -sg_results[k]['cv_r2']):
            r = sg_results[fname]
            marker = " ★" if fname == best else ""
            print(f"    {fname:>20}: CV_R2={r['cv_r2']:>7.3f}, n={r['n']}, y_CV={r['y_cv']}%{marker}", flush=True)


# ===================================================================
# PHASE 4d: dQ features ↔ kWh/%SOC correlation
# ===================================================================
print("\n" + "=" * 80, flush=True)
print("PHASE 4d: dQ features ↔ kWh/%SOC correlation per subgroup", flush=True)
print("=" * 80, flush=True)

for sg in SUBGROUPS:
    sg_df = df[df['analysis_subgroup'] == sg]
    kwh_map = sg_df.set_index('vehicle_id')['kwh_per_soc_median'].to_dict()

    print(f"\n  {sg}:", flush=True)
    for fname in ['peak_v', 'mean_band_36_38', 'mean_band_365_375',
                   'ratio_mid_hi', 'session_dqdv']:
        common = [(veh_features[c][fname], kwh_map[c])
                  for c in veh_features
                  if vehicles.get(c) == sg
                  and fname in veh_features[c]
                  and kwh_map.get(c) and kwh_map[c] > 0]
        if len(common) >= 15:
            x = [p[0] for p in common]
            y = [p[1] for p in common]
            rho, p_val = spearmanr(x, y)
            r_pear, _ = pearsonr(x, y)
            print(f"    {fname:>20} ↔ kWh: ρ={rho:>6.3f} (p={p_val:.3f}), r={r_pear:>6.3f}, n={len(common)}", flush=True)


# ===================================================================
# PHASE 4e: Combined dQ feature score (multi-feature → single score)
# ===================================================================
print("\n" + "=" * 80, flush=True)
print("PHASE 4e: Multi-feature dQ → single health score via Ridge", flush=True)
print("=" * 80, flush=True)

# For each subgroup, combine the best dQ features into a single score
# using Ridge regression trained to predict kWh/%SOC

COMBO_FEATURES = ['peak_v', 'mean_band_36_38', 'ratio_mid_hi', 'session_dqdv']

phase4e_results = {}
for sg in SUBGROUPS:
    sg_df = df[df['analysis_subgroup'] == sg]
    kwh_map = sg_df.set_index('vehicle_id')['kwh_per_soc_median'].to_dict()

    # Vehicles with all features + kWh/%SOC
    all_feat_cids = [c for c in veh_features
                     if vehicles.get(c) == sg
                     and all(f in veh_features[c] for f in COMBO_FEATURES)
                     and kwh_map.get(c) and kwh_map[c] > 0]

    all_cids = [c for c in veh_features
                if vehicles.get(c) == sg
                and all(f in veh_features[c] for f in COMBO_FEATURES)]

    if len(all_feat_cids) < 25 or len(all_cids) < 25:
        print(f"  {sg}: {len(all_feat_cids)} train / {len(all_cids)} total, skip", flush=True)
        continue

    # Build feature matrix
    X_train = np.array([[veh_features[c][f] for f in COMBO_FEATURES] for c in all_feat_cids])
    y_train = np.array([kwh_map[c] for c in all_feat_cids])
    X_all = np.array([[veh_features[c][f] for f in COMBO_FEATURES] for c in all_cids])

    sc = StandardScaler()
    X_train_sc = sc.fit_transform(X_train)
    X_all_sc = sc.transform(X_all)

    # 5-fold CV of Ridge prediction
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []
    for tri, tei in kf.split(X_train_sc):
        ridge = Ridge(alpha=1.0).fit(X_train_sc[tri], y_train[tri])
        pred = ridge.predict(X_train_sc[tei])
        cv_scores.append(float(r2_score(y_train[tei], pred)))

    # Full model
    ridge_full = Ridge(alpha=1.0).fit(X_train_sc, y_train)
    pred_all = ridge_full.predict(X_all_sc)
    combo_vals = {all_cids[i]: float(pred_all[i]) for i in range(len(all_cids))}

    r = wdf_test(combo_vals, sg, df)

    print(f"  {sg}: Ridge dQ→kWh CV R2={np.mean(cv_scores):.3f}", flush=True)
    print(f"    Ridge coefficients: {dict(zip(COMBO_FEATURES, ridge_full.coef_.round(3)))}", flush=True)
    if r:
        print(f"    WDF CV_R2 of combo score: {r['cv_r2']:.3f} (n={r['n']})", flush=True)
        phase4e_results[sg] = {
            'ridge_cv_r2': round(float(np.mean(cv_scores)), 4),
            'wdf_cv_r2': r['cv_r2'],
            'n': r['n'],
            'coefficients': dict(zip(COMBO_FEATURES, ridge_full.coef_.round(4).tolist())),
        }


# ===================================================================
# PHASE 4f: dQ/dV features as additional WDF predictors (augmented bins)
# ===================================================================
print("\n" + "=" * 80, flush=True)
print("PHASE 4f: Usage bins + dQ/dV features as augmented WDF input", flush=True)
print("=" * 80, flush=True)

# Instead of using dQ feature as WDF TARGET,
# add dQ features as additional PREDICTORS alongside usage bins
# and test against kWh/%SOC as target

phase4f_results = {}
for sg in SUBGROUPS:
    sg_df = df[df['analysis_subgroup'] == sg].copy()
    mask = sg_df['kwh_per_soc_median'].notna() & (sg_df['kwh_per_soc_median'] > 0)
    sg_kwh = sg_df[mask].dropna(subset=ALL_BINS)

    if len(sg_kwh) < 25:
        continue

    # Baseline: usage bins only → kWh/%SOC
    X_base = sg_kwh[ALL_BINS].fillna(0).values
    y = sg_kwh['kwh_per_soc_median'].values
    cv_base = cv_wdf(X_base, y)

    # Augmented: usage bins + dQ features
    dq_feat_cols = ['peak_v', 'mean_band_36_38']
    sg_kwh_aug = sg_kwh.copy()
    for f in dq_feat_cols:
        sg_kwh_aug[f] = sg_kwh_aug['vehicle_id'].map(
            lambda c: veh_features.get(c, {}).get(f))

    sg_kwh_aug = sg_kwh_aug.dropna(subset=dq_feat_cols)

    if len(sg_kwh_aug) < 25:
        print(f"  {sg}: {len(sg_kwh_aug)} with dQ features, skip", flush=True)
        continue

    X_aug = sg_kwh_aug[ALL_BINS + dq_feat_cols].fillna(0).values
    y_aug = sg_kwh_aug['kwh_per_soc_median'].values

    # Use Ridge instead of WDF for augmented (more features)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    sc = StandardScaler()

    # Base
    cv_base_scores = []
    for tri, tei in kf.split(X_base):
        Xs = sc.fit_transform(X_base[tri])
        Xte = sc.transform(X_base[tei])
        reg = Ridge(alpha=1.0).fit(Xs, y[tri])
        cv_base_scores.append(float(r2_score(y[tei], reg.predict(Xte))))

    # Augmented
    cv_aug_scores = []
    for tri, tei in kf.split(X_aug):
        Xs = sc.fit_transform(X_aug[tri])
        Xte = sc.transform(X_aug[tei])
        reg = Ridge(alpha=1.0).fit(Xs, y_aug[tri])
        cv_aug_scores.append(float(r2_score(y_aug[tei], reg.predict(Xte))))

    base_cv = float(np.mean(cv_base_scores))
    aug_cv = float(np.mean(cv_aug_scores))
    delta = aug_cv - base_cv

    phase4f_results[sg] = {
        'base_cv_r2': round(base_cv, 4),
        'augmented_cv_r2': round(aug_cv, 4),
        'delta': round(delta, 4),
        'n_base': len(X_base),
        'n_aug': len(X_aug),
    }

    print(f"  {sg}: base={base_cv:.3f} → augmented={aug_cv:.3f} "
          f"(Δ={delta:+.3f}), n_base={len(X_base)}, n_aug={len(X_aug)}", flush=True)


# ===================================================================
# GRAND SUMMARY
# ===================================================================
print("\n" + "=" * 80, flush=True)
print("PHASE 4 GRAND SUMMARY", flush=True)
print("=" * 80, flush=True)

print("\n--- Best single dQ feature per subgroup (Phase 4c) ---")
for sg in SUBGROUPS:
    if sg in phase4c_results and phase4c_results[sg]:
        best = max(phase4c_results[sg], key=lambda k: phase4c_results[sg][k]['cv_r2'])
        r = phase4c_results[sg][best]
        print(f"  {sg}: {best} → CV_R2={r['cv_r2']:.3f} (n={r['n']})")

print("\n--- Combined dQ score (Phase 4e) ---")
for sg in SUBGROUPS:
    if sg in phase4e_results:
        r = phase4e_results[sg]
        print(f"  {sg}: WDF CV_R2={r['wdf_cv_r2']:.3f} (Ridge dQ→kWh R2={r['ridge_cv_r2']:.3f})")

print("\n--- Augmented WDF: bins + dQ features → kWh/%SOC (Phase 4f) ---")
for sg in SUBGROUPS:
    if sg in phase4f_results:
        r = phase4f_results[sg]
        print(f"  {sg}: {r['base_cv_r2']:.3f} → {r['augmented_cv_r2']:.3f} (Δ={r['delta']:+.3f})")

# Save
output = {
    'phase4c_per_subgroup': phase4c_results,
    'phase4e_combined': phase4e_results,
    'phase4f_augmented': phase4f_results,
}
def clean_for_json(obj):
    if isinstance(obj, dict):
        return {k: clean_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [clean_for_json(i) for i in obj]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj

with open('../data/005_0225_dqdv_peak_universal_marker/data/v10_dq_phase4_results.json', 'w') as f:
    json.dump(clean_for_json(output), f, indent=2)

print(f"\nTotal time: {time.time()-t0:.0f}s", flush=True)
print("Saved to data/v10_dq_phase4_results.json", flush=True)
