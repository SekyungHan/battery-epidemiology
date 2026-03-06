#!/usr/bin/env python3
"""
Phase 6: Generalizability & Robustness Testing
================================================
6a: Bootstrap CI on Augmented WDF (200 iterations) — statistical robustness
6b: Unified model (all subgroups combined) — can one model work everywhere?
6c: Cross-subgroup feature weight analysis — are patterns consistent?
6d: Physical explanation — WHY different features matter for different subgroups
6e: Stratified holdout test — 80/20 split repeated 50 times
6f: Simple peak_v threshold classifier — practical usability
"""
import pickle, csv, json, numpy as np, time, sys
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
print("=" * 80, flush=True)
print("Phase 6: Generalizability & Robustness Testing", flush=True)
print("=" * 80, flush=True)
print("Loading data...", flush=True)

# NOTE: dq_profiles_cache.pkl was lost when battery_paper/ was archived.
# To regenerate, extract slow-charge CC profiles from TimescaleDB (see analyses/001 for profile structure).
# Each profile: {v: [voltages], q: [charges]} per charging session.
# Results already exist in data/v10_dq_phase6_results.json.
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
DQ_FEATURES = ['peak_v', 'mean_band_36_38', 'ratio_mid_hi', 'session_dqdv']

df = pd.read_csv('../data/000_0218_dataset_construction/data/v10_merged.csv')
print(f"  Loaded {len(df)} vehicles, {len(all_profiles)} with profiles", flush=True)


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

def cv_wdf(X, y, n_comp=4, random_state=42):
    kf = KFold(n_splits=5, shuffle=True, random_state=random_state)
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


# === Extract features (same as Phase 4) ===
print("\nExtracting per-vehicle dQ/dV features...", flush=True)

veh_features = {}
for sg in SUBGROUPS:
    sg_cids = [c for c, s in vehicles.items() if s == sg and c in all_profiles and all_profiles[c]]
    for cid in sg_cids:
        feat_lists = defaultdict(list)
        for p in all_profiles[cid]:
            v_mid, dqdv = compute_dqdv_curve(p['v'], p['q'])
            if v_mid is None:
                continue
            peak_idx = np.argmax(dqdv)
            feat_lists['peak_v'].append(float(v_mid[peak_idx]))
            feat_lists['peak_h'].append(float(dqdv[peak_idx]))
            for v_lo, v_hi, label in [(3.6, 3.8, 'band_36_38'),
                                       (3.65, 3.75, 'band_365_375')]:
                mask = (v_mid >= v_lo) & (v_mid <= v_hi)
                if mask.sum() >= 3:
                    feat_lists[f'mean_{label}'].append(float(np.mean(dqdv[mask])))
            mask_mid = (v_mid >= 3.6) & (v_mid <= 3.8)
            mask_hi = (v_mid >= 3.8) & (v_mid <= 4.0)
            if mask_mid.sum() >= 3 and mask_hi.sum() >= 3:
                m_mid = float(np.mean(dqdv[mask_mid]))
                m_hi = float(np.mean(dqdv[mask_hi]))
                if m_hi > 0.1:
                    feat_lists['ratio_mid_hi'].append(m_mid / m_hi)
            total_dq = p['q'][-1] - p['q'][0]
            total_dv = p['v'][-1] - p['v'][0]
            if total_dv > 0.02:
                feat_lists['session_dqdv'].append(total_dq / total_dv)
        veh_feat = {}
        for fname, vals in feat_lists.items():
            if len(vals) >= 3:
                veh_feat[fname] = float(np.median(vals))
        if veh_feat:
            veh_features[cid] = veh_feat

print(f"  {len(veh_features)} vehicles with features", flush=True)


def augmented_wdf_test(sg_name, feature_list, random_state=42, n_comp=4):
    """Run augmented WDF: bins + selected dQ features → kWh/%SOC"""
    sg_df = df[df['analysis_subgroup'] == sg_name].copy()
    sg_cids = [c for c in sg_df['vehicle_id'] if c in veh_features]

    # Build feature matrix
    feat_cols = ALL_BINS + feature_list
    rows = []
    for cid in sg_cids:
        row = sg_df[sg_df['vehicle_id'] == cid].iloc[0]
        has_all = all(f in veh_features[cid] for f in feature_list)
        has_target = pd.notna(row['kwh_per_soc_median'])
        if has_all and has_target:
            x = [float(row[b]) if pd.notna(row[b]) else 0 for b in ALL_BINS]
            x += [veh_features[cid][f] for f in feature_list]
            rows.append({'cid': cid, 'x': x, 'y': float(row['kwh_per_soc_median'])})

    if len(rows) < 25:
        return None

    X = np.array([r['x'] for r in rows])
    y = np.array([r['y'] for r in rows])

    return cv_wdf(X, y, n_comp, random_state)


# ===================================================================
# PHASE 6a: Bootstrap Confidence Intervals
# ===================================================================
print("\n" + "=" * 80, flush=True)
print("PHASE 6a: Bootstrap CI on Augmented WDF (200 iterations)", flush=True)
print("=" * 80, flush=True)

bootstrap_results = {}
N_BOOTSTRAP = 200
BEST_COMBOS = {
    'MEB_96S': DQ_FEATURES,  # all_4
    'EV6_platform': DQ_FEATURES,  # all_4
    'Commercial_90S': ['mean_band_36_38'],  # mean_mid only
    'Niro_Kona_98S': ['peak_v', 'ratio_mid_hi'],  # peak_v + ratio
    'IONIQ5': ['mean_band_36_38'],  # mean_mid only
}

for sg in SUBGROUPS:
    if sg == 'HK_96S':  # too small, skip
        continue

    features = BEST_COMBOS.get(sg, DQ_FEATURES)

    # Get usable data
    sg_df = df[df['analysis_subgroup'] == sg].copy()
    sg_cids = [c for c in sg_df['vehicle_id'] if c in veh_features]

    rows = []
    for cid in sg_cids:
        row = sg_df[sg_df['vehicle_id'] == cid].iloc[0]
        has_all = all(f in veh_features[cid] for f in features)
        has_target = pd.notna(row['kwh_per_soc_median'])
        if has_all and has_target:
            x = [float(row[b]) if pd.notna(row[b]) else 0 for b in ALL_BINS]
            x += [veh_features[cid][f] for f in features]
            rows.append({'x': x, 'y': float(row['kwh_per_soc_median'])})

    if len(rows) < 25:
        print(f"  {sg}: skipped (n={len(rows)})", flush=True)
        continue

    X = np.array([r['x'] for r in rows])
    y = np.array([r['y'] for r in rows])

    # Run baseline
    baseline = cv_wdf(X, y, random_state=42)

    # Bootstrap: resample rows, run 5-fold CV each time
    boot_scores = []
    for i in range(N_BOOTSTRAP):
        idx = np.random.RandomState(i).choice(len(X), len(X), replace=True)
        Xb, yb = X[idx], y[idx]
        try:
            score = cv_wdf(Xb, yb, random_state=i)
            if score is not None:
                boot_scores.append(score)
        except:
            pass
        if (i+1) % 50 == 0:
            print(f"  {sg}: {i+1}/{N_BOOTSTRAP} done", flush=True)

    ci_lo = float(np.percentile(boot_scores, 2.5))
    ci_hi = float(np.percentile(boot_scores, 97.5))
    ci_med = float(np.median(boot_scores))

    bootstrap_results[sg] = {
        'features': features,
        'n': len(rows),
        'baseline_cv_r2': round(baseline, 4) if baseline else None,
        'bootstrap_median': round(ci_med, 4),
        'ci_95_lo': round(ci_lo, 4),
        'ci_95_hi': round(ci_hi, 4),
        'n_boot': len(boot_scores),
    }
    print(f"  {sg}: baseline={baseline:.4f}, 95% CI=[{ci_lo:.4f}, {ci_hi:.4f}], "
          f"med={ci_med:.4f}, n={len(rows)}", flush=True)

# Also bootstrap the "bins only" baseline for comparison
print("\n  Bootstrapping bins-only baselines...", flush=True)
for sg in SUBGROUPS:
    if sg == 'HK_96S':
        continue

    sg_df = df[df['analysis_subgroup'] == sg].copy()
    sg_df = sg_df[sg_df['kwh_per_soc_median'].notna()]
    if len(sg_df) < 25:
        continue

    X_bins = sg_df[ALL_BINS].fillna(0).values
    y = sg_df['kwh_per_soc_median'].values

    baseline = cv_wdf(X_bins, y, random_state=42)

    boot_scores = []
    for i in range(N_BOOTSTRAP):
        idx = np.random.RandomState(i).choice(len(X_bins), len(X_bins), replace=True)
        try:
            score = cv_wdf(X_bins[idx], y[idx], random_state=i)
            if score is not None:
                boot_scores.append(score)
        except:
            pass

    ci_lo = float(np.percentile(boot_scores, 2.5))
    ci_hi = float(np.percentile(boot_scores, 97.5))

    if sg in bootstrap_results:
        bootstrap_results[sg]['bins_only_cv_r2'] = round(baseline, 4) if baseline else None
        bootstrap_results[sg]['bins_only_ci_lo'] = round(ci_lo, 4)
        bootstrap_results[sg]['bins_only_ci_hi'] = round(ci_hi, 4)

    print(f"  {sg} bins-only: baseline={baseline:.4f}, 95% CI=[{ci_lo:.4f}, {ci_hi:.4f}]", flush=True)

print(f"\n  Phase 6a done in {time.time()-t0:.0f}s", flush=True)


# ===================================================================
# PHASE 6b: Unified Model — One Model for All Subgroups
# ===================================================================
print("\n" + "=" * 80, flush=True)
print("PHASE 6b: Unified Model (all subgroups combined)", flush=True)
print("=" * 80, flush=True)

t1 = time.time()

# Test: Train on ALL data combined, test per-subgroup
# Question: Does a universal model work everywhere?

# Build combined dataset with all_4 features
all_rows = []
for sg in SUBGROUPS:
    if sg == 'HK_96S':
        continue
    sg_df = df[df['analysis_subgroup'] == sg].copy()
    for _, row in sg_df.iterrows():
        cid = row['vehicle_id']
        if cid not in veh_features:
            continue
        if not all(f in veh_features[cid] for f in DQ_FEATURES):
            continue
        if pd.isna(row['kwh_per_soc_median']):
            continue
        x = [float(row[b]) if pd.notna(row[b]) else 0 for b in ALL_BINS]
        x += [veh_features[cid][f] for f in DQ_FEATURES]
        all_rows.append({
            'sg': sg, 'cid': cid,
            'x': x, 'y': float(row['kwh_per_soc_median'])
        })

print(f"  Combined dataset: {len(all_rows)} vehicles from {len(set(r['sg'] for r in all_rows))} subgroups", flush=True)

X_all = np.array([r['x'] for r in all_rows])
y_all = np.array([r['y'] for r in all_rows])
sg_labels = np.array([r['sg'] for r in all_rows])

# Test 1: 5-fold CV on combined data
combined_cv = cv_wdf(X_all, y_all, random_state=42)
print(f"  Combined 5-fold CV R²: {combined_cv:.4f}", flush=True)

# Test 2: Leave-One-Subgroup-Out (LOSO)
# Train on all other subgroups, predict this subgroup
print("\n  Leave-One-Subgroup-Out:", flush=True)
loso_results = {}
for test_sg in SUBGROUPS:
    if test_sg == 'HK_96S':
        continue

    test_mask = sg_labels == test_sg
    train_mask = ~test_mask

    if test_mask.sum() < 10 or train_mask.sum() < 30:
        print(f"    {test_sg}: skipped (test={test_mask.sum()}, train={train_mask.sum()})", flush=True)
        continue

    X_train, y_train = X_all[train_mask], y_all[train_mask]
    X_test, y_test = X_all[test_mask], y_all[test_mask]

    try:
        r = run_wdf(X_train, y_train)
        X_test_s = r['sc'].transform(X_test)
        inv = np.linalg.pinv(r['rot'].T @ r['rot'])
        fst = X_test_s @ r['rot'] @ inv
        pred = r['reg'].predict(fst)
        loso_r2 = float(r2_score(y_test, pred))
    except Exception as e:
        loso_r2 = None
        print(f"    {test_sg}: error - {e}", flush=True)
        continue

    # Compare with per-subgroup model
    per_sg_cv = augmented_wdf_test(test_sg, DQ_FEATURES)

    loso_results[test_sg] = {
        'loso_r2': round(loso_r2, 4),
        'per_sg_cv_r2': round(per_sg_cv, 4) if per_sg_cv else None,
        'n_train': int(train_mask.sum()),
        'n_test': int(test_mask.sum()),
    }
    psg_str = f"{per_sg_cv:.4f}" if per_sg_cv else "N/A"
    print(f"    {test_sg}: LOSO R²={loso_r2:.4f} vs per-subgroup CV={psg_str} "
          f"(train={train_mask.sum()}, test={test_mask.sum()})", flush=True)

# Test 3: Normalized target (z-score within subgroup) for unified model
print("\n  Normalized-target unified model:", flush=True)
# Normalize kWh/%SOC within each subgroup to z-scores, then combine
norm_rows = []
for sg in SUBGROUPS:
    if sg == 'HK_96S':
        continue
    sg_items = [r for r in all_rows if r['sg'] == sg]
    if len(sg_items) < 10:
        continue
    ys = np.array([r['y'] for r in sg_items])
    y_mean, y_std = ys.mean(), ys.std()
    if y_std < 1e-10:
        continue
    for r in sg_items:
        norm_rows.append({
            'sg': r['sg'], 'x': r['x'],
            'y_norm': (r['y'] - y_mean) / y_std,
            'y_orig': r['y'], 'y_mean': y_mean, 'y_std': y_std
        })

X_norm = np.array([r['x'] for r in norm_rows])
y_norm = np.array([r['y_norm'] for r in norm_rows])
sg_norm = np.array([r['sg'] for r in norm_rows])

norm_cv = cv_wdf(X_norm, y_norm, random_state=42)
print(f"  Normalized combined CV R²: {norm_cv:.4f}", flush=True)

# LOSO with normalized targets
for test_sg in SUBGROUPS:
    if test_sg == 'HK_96S':
        continue
    test_mask = sg_norm == test_sg
    train_mask = ~test_mask
    if test_mask.sum() < 10:
        continue

    try:
        r = run_wdf(X_norm[train_mask], y_norm[train_mask])
        X_test_s = r['sc'].transform(X_norm[test_mask])
        inv = np.linalg.pinv(r['rot'].T @ r['rot'])
        fst = X_test_s @ r['rot'] @ inv
        pred = r['reg'].predict(fst)
        loso_r2 = float(r2_score(y_norm[test_mask], pred))
    except:
        loso_r2 = None
        continue

    if test_sg in loso_results:
        loso_results[test_sg]['norm_loso_r2'] = round(loso_r2, 4)
    print(f"    {test_sg}: Normalized LOSO R²={loso_r2:.4f}", flush=True)

print(f"\n  Phase 6b done in {time.time()-t1:.0f}s", flush=True)


# ===================================================================
# PHASE 6c: Cross-subgroup feature weight analysis
# ===================================================================
print("\n" + "=" * 80, flush=True)
print("PHASE 6c: Feature weight consistency across subgroups", flush=True)
print("=" * 80, flush=True)

t2 = time.time()

# Use Ridge regression (bins + all_4 dQ → kWh) per subgroup
# Compare standardized coefficients across subgroups
feat_weights = {}
for sg in SUBGROUPS:
    if sg == 'HK_96S':
        continue

    sg_df = df[df['analysis_subgroup'] == sg].copy()
    rows = []
    for _, row in sg_df.iterrows():
        cid = row['vehicle_id']
        if cid not in veh_features:
            continue
        if not all(f in veh_features[cid] for f in DQ_FEATURES):
            continue
        if pd.isna(row['kwh_per_soc_median']):
            continue
        x = [float(row[b]) if pd.notna(row[b]) else 0 for b in ALL_BINS]
        x += [veh_features[cid][f] for f in DQ_FEATURES]
        rows.append({'x': x, 'y': float(row['kwh_per_soc_median'])})

    if len(rows) < 25:
        continue

    X = np.array([r['x'] for r in rows])
    y = np.array([r['y'] for r in rows])

    sc = StandardScaler()
    Xs = sc.fit_transform(X)
    y_s = (y - y.mean()) / (y.std() + 1e-10)

    ridge = Ridge(alpha=1.0).fit(Xs, y_s)
    coefs = ridge.coef_

    # Extract dQ feature coefficients (last 4)
    dq_coefs = {}
    for i, fname in enumerate(DQ_FEATURES):
        dq_coefs[fname] = round(float(coefs[len(ALL_BINS) + i]), 4)

    # Also get top 3 bin coefficients
    bin_coefs = {ALL_BINS[i]: round(float(coefs[i]), 4) for i in range(len(ALL_BINS))}
    top_bins = sorted(bin_coefs.items(), key=lambda x: abs(x[1]), reverse=True)[:3]

    feat_weights[sg] = {
        'dq_coefs': dq_coefs,
        'top_bins': dict(top_bins),
        'n': len(rows),
    }
    print(f"  {sg} (n={len(rows)}):", flush=True)
    print(f"    dQ coefs: peak_v={dq_coefs['peak_v']:.3f}, mean_mid={dq_coefs['mean_band_36_38']:.3f}, "
          f"ratio={dq_coefs['ratio_mid_hi']:.3f}, session={dq_coefs['session_dqdv']:.3f}", flush=True)
    print(f"    Top bins: {dict(top_bins)}", flush=True)

# Cross-subgroup consistency: sign agreement for each dQ feature
print("\n  Feature sign consistency:", flush=True)
for fname in DQ_FEATURES:
    signs = []
    for sg in feat_weights:
        signs.append(np.sign(feat_weights[sg]['dq_coefs'][fname]))
    agreement = sum(1 for s in signs if s == signs[0]) / len(signs)
    direction = '+' if np.mean(signs) > 0 else '-'
    print(f"    {fname}: {direction} ({agreement*100:.0f}% agree) "
          f"values={[feat_weights[sg]['dq_coefs'][fname] for sg in feat_weights]}", flush=True)

print(f"\n  Phase 6c done in {time.time()-t2:.0f}s", flush=True)


# ===================================================================
# PHASE 6d: Physical explanation — cell architecture vs feature importance
# ===================================================================
print("\n" + "=" * 80, flush=True)
print("PHASE 6d: Physical explanations for subgroup differences", flush=True)
print("=" * 80, flush=True)

t3 = time.time()

# Hypothesis: peak_v works best for subgroups with consistent cell chemistry/architecture
# MEB (96S, NMC pouch) and EV6 (192S, NMC pouch) → peak_v dominant
# Commercial (90S, LFP?) and Niro_Kona (98S, older NMC) → different

# Analysis 1: Voltage range coverage per subgroup
print("  Charging voltage range distribution per subgroup:", flush=True)
voltage_stats = {}
for sg in SUBGROUPS:
    if sg == 'HK_96S':
        continue
    sg_cids = [c for c, s in vehicles.items() if s == sg and c in all_profiles]
    all_v_ranges = []
    all_v_mins = []
    all_v_maxs = []
    for cid in sg_cids:
        for p in all_profiles[cid]:
            v_range = p['v'][-1] - p['v'][0]
            all_v_ranges.append(v_range)
            all_v_mins.append(p['v'][0])
            all_v_maxs.append(p['v'][-1])

    if all_v_ranges:
        voltage_stats[sg] = {
            'median_range': round(float(np.median(all_v_ranges)), 3),
            'median_v_min': round(float(np.median(all_v_mins)), 3),
            'median_v_max': round(float(np.median(all_v_maxs)), 3),
            'n_profiles': len(all_v_ranges),
        }
        print(f"  {sg}: V_range={np.median(all_v_ranges):.3f}V, "
              f"V_min={np.median(all_v_mins):.3f}, V_max={np.median(all_v_maxs):.3f}, "
              f"n={len(all_v_ranges)}", flush=True)

# Analysis 2: dQ/dV curve shape comparison across subgroups
# Average dQ/dV curve per subgroup (at common voltage grid)
print("\n  Average dQ/dV curves per subgroup:", flush=True)
v_common = np.arange(3.50, 4.20, 0.005)
avg_curves = {}
for sg in SUBGROUPS:
    if sg == 'HK_96S':
        continue
    sg_cids = [c for c, s in vehicles.items() if s == sg and c in all_profiles]
    all_dqdv = []
    for cid in sg_cids[:100]:  # sample for speed
        for p in all_profiles[cid][:5]:
            v_mid, dqdv = compute_dqdv_curve(p['v'], p['q'])
            if v_mid is None:
                continue
            if v_mid[0] <= 3.52 and v_mid[-1] >= 4.18:
                try:
                    f = interp1d(v_mid, dqdv, kind='linear', bounds_error=True)
                    all_dqdv.append(f(v_common))
                except:
                    pass

    if all_dqdv:
        avg = np.mean(all_dqdv, axis=0)
        std = np.std(all_dqdv, axis=0)
        peak_idx = np.argmax(avg)
        avg_curves[sg] = {
            'peak_voltage': round(float(v_common[peak_idx]), 3),
            'peak_height': round(float(avg[peak_idx]), 2),
            'n_curves': len(all_dqdv),
            # Shape ratio: mid-band vs high-band
            'mid_band_mean': round(float(np.mean(avg[(v_common >= 3.6) & (v_common <= 3.8)])), 2),
            'high_band_mean': round(float(np.mean(avg[(v_common >= 3.8) & (v_common <= 4.0)])), 2),
        }
        print(f"  {sg}: peak@{v_common[peak_idx]:.3f}V (height={avg[peak_idx]:.1f}), "
              f"mid={avg_curves[sg]['mid_band_mean']:.1f}, hi={avg_curves[sg]['high_band_mean']:.1f}, "
              f"n_curves={len(all_dqdv)}", flush=True)
    else:
        print(f"  {sg}: no curves with full 3.50-4.20V coverage", flush=True)

# Analysis 3: peak_v spread vs WDF effectiveness
# Hypothesis: peak_v works when there's enough spread (variance) in peak position
print("\n  peak_v distribution per subgroup:", flush=True)
pv_spread = {}
for sg in SUBGROUPS:
    if sg == 'HK_96S':
        continue
    pvs = [veh_features[c]['peak_v'] for c in veh_features
           if vehicles.get(c) == sg and 'peak_v' in veh_features[c]]
    if pvs:
        pv_spread[sg] = {
            'n': len(pvs),
            'mean': round(float(np.mean(pvs)), 3),
            'std': round(float(np.std(pvs)), 4),
            'range': round(float(np.max(pvs) - np.min(pvs)), 3),
            'iqr': round(float(np.percentile(pvs, 75) - np.percentile(pvs, 25)), 4),
        }
        print(f"  {sg}: n={len(pvs)}, mean={np.mean(pvs):.3f}V, "
              f"std={np.std(pvs):.4f}V, IQR={pv_spread[sg]['iqr']:.4f}V, "
              f"range={pv_spread[sg]['range']:.3f}V", flush=True)

# Analysis 4: kWh/%SOC spread per subgroup
print("\n  kWh/%SOC distribution per subgroup:", flush=True)
kwh_spread = {}
for sg in SUBGROUPS:
    if sg == 'HK_96S':
        continue
    sg_df = df[(df['analysis_subgroup'] == sg) & (df['kwh_per_soc_median'].notna())]
    vals = sg_df['kwh_per_soc_median'].values
    if len(vals) > 0:
        kwh_spread[sg] = {
            'n': len(vals),
            'mean': round(float(np.mean(vals)), 3),
            'std': round(float(np.std(vals)), 4),
            'cv': round(float(np.std(vals) / abs(np.mean(vals)) * 100), 1),
        }
        print(f"  {sg}: n={len(vals)}, mean={np.mean(vals):.3f}, "
              f"std={np.std(vals):.4f}, CV={kwh_spread[sg]['cv']:.1f}%", flush=True)

# Analysis 5: peak_v vs kWh Spearman per subgroup — is there a threshold for when peak_v "works"?
print("\n  peak_v ↔ kWh correlation threshold analysis:", flush=True)
pv_kwh_corr = {}
for sg in SUBGROUPS:
    if sg == 'HK_96S':
        continue
    sg_df = df[(df['analysis_subgroup'] == sg) & (df['kwh_per_soc_median'].notna())].copy()
    pvs = []
    kwhs = []
    for _, row in sg_df.iterrows():
        cid = row['vehicle_id']
        if cid in veh_features and 'peak_v' in veh_features[cid]:
            pvs.append(veh_features[cid]['peak_v'])
            kwhs.append(float(row['kwh_per_soc_median']))

    if len(pvs) > 10:
        rho, p = spearmanr(pvs, kwhs)
        pv_kwh_corr[sg] = {
            'n': len(pvs),
            'spearman_rho': round(float(rho), 4),
            'p_value': float(p),
            'pv_std': round(float(np.std(pvs)), 4),
        }
        # Does peak_v spread predict when peak_v is useful for WDF?
        print(f"  {sg}: ρ(peak_v, kWh)={rho:.3f} (p={p:.2e}), peak_v_std={np.std(pvs):.4f}", flush=True)

print(f"\n  Phase 6d done in {time.time()-t3:.0f}s", flush=True)


# ===================================================================
# PHASE 6e: Stratified Holdout (80/20 repeated 50 times)
# ===================================================================
print("\n" + "=" * 80, flush=True)
print("PHASE 6e: Repeated 80/20 Holdout Validation", flush=True)
print("=" * 80, flush=True)

t4 = time.time()

holdout_results = {}
N_HOLDOUT = 50

for sg in SUBGROUPS:
    if sg == 'HK_96S':
        continue

    features = BEST_COMBOS.get(sg, DQ_FEATURES)
    sg_df = df[df['analysis_subgroup'] == sg].copy()
    rows = []
    for _, row in sg_df.iterrows():
        cid = row['vehicle_id']
        if cid not in veh_features:
            continue
        if not all(f in veh_features[cid] for f in features):
            continue
        if pd.isna(row['kwh_per_soc_median']):
            continue
        x = [float(row[b]) if pd.notna(row[b]) else 0 for b in ALL_BINS]
        x += [veh_features[cid][f] for f in features]
        rows.append({'x': x, 'y': float(row['kwh_per_soc_median'])})

    if len(rows) < 30:
        continue

    X = np.array([r['x'] for r in rows])
    y = np.array([r['y'] for r in rows])

    # Augmented WDF holdout scores
    aug_scores = []
    # Bins-only WDF holdout scores
    bins_scores = []

    for i in range(N_HOLDOUT):
        rng = np.random.RandomState(i)
        idx = rng.permutation(len(X))
        split = int(0.8 * len(X))
        train_idx, test_idx = idx[:split], idx[split:]

        # Augmented
        try:
            r = run_wdf(X[train_idx], y[train_idx])
            Xte = r['sc'].transform(X[test_idx])
            inv = np.linalg.pinv(r['rot'].T @ r['rot'])
            fst = Xte @ r['rot'] @ inv
            aug_scores.append(float(r2_score(y[test_idx], r['reg'].predict(fst))))
        except:
            pass

        # Bins-only
        X_bins = X[:, :len(ALL_BINS)]
        try:
            r = run_wdf(X_bins[train_idx], y[train_idx])
            Xte = r['sc'].transform(X_bins[test_idx])
            inv = np.linalg.pinv(r['rot'].T @ r['rot'])
            fst = Xte @ r['rot'] @ inv
            bins_scores.append(float(r2_score(y[test_idx], r['reg'].predict(fst))))
        except:
            pass

    if aug_scores:
        holdout_results[sg] = {
            'n': len(rows),
            'features': features,
            'aug_mean': round(float(np.mean(aug_scores)), 4),
            'aug_std': round(float(np.std(aug_scores)), 4),
            'aug_median': round(float(np.median(aug_scores)), 4),
            'bins_mean': round(float(np.mean(bins_scores)), 4) if bins_scores else None,
            'bins_std': round(float(np.std(bins_scores)), 4) if bins_scores else None,
            'improvement': round(float(np.mean(aug_scores)) - float(np.mean(bins_scores)), 4) if bins_scores else None,
            'n_holdout': len(aug_scores),
        }
        print(f"  {sg}: Augmented={np.mean(aug_scores):.4f}±{np.std(aug_scores):.4f}, "
              f"Bins-only={np.mean(bins_scores):.4f}±{np.std(bins_scores):.4f}, "
              f"Δ={np.mean(aug_scores)-np.mean(bins_scores):.4f}", flush=True)

print(f"\n  Phase 6e done in {time.time()-t4:.0f}s", flush=True)


# ===================================================================
# PHASE 6f: Simple peak_v threshold classifier
# ===================================================================
print("\n" + "=" * 80, flush=True)
print("PHASE 6f: peak_v as simple threshold classifier", flush=True)
print("=" * 80, flush=True)

t5 = time.time()

# Can peak_v alone classify "degraded" vs "healthy" batteries?
# Define "degraded" = bottom 25% of kWh/%SOC within subgroup
threshold_results = {}

for sg in SUBGROUPS:
    if sg == 'HK_96S':
        continue

    sg_df = df[(df['analysis_subgroup'] == sg) & (df['kwh_per_soc_median'].notna())].copy()
    pvs = []
    kwhs = []
    cids = []
    for _, row in sg_df.iterrows():
        cid = row['vehicle_id']
        if cid in veh_features and 'peak_v' in veh_features[cid]:
            pvs.append(veh_features[cid]['peak_v'])
            kwhs.append(float(row['kwh_per_soc_median']))
            cids.append(cid)

    if len(pvs) < 20:
        continue

    pvs = np.array(pvs)
    kwhs = np.array(kwhs)

    # Define degraded = bottom 25% kWh
    kwh_q25 = np.percentile(kwhs, 25)
    is_degraded = kwhs < kwh_q25

    # Find optimal peak_v threshold via ROC-like sweep
    best_acc = 0
    best_thr = None
    for thr in np.percentile(pvs, np.arange(10, 91, 5)):
        # Low peak_v = degraded (peak shifts left with degradation)
        pred_degraded = pvs < thr
        correct = (pred_degraded == is_degraded).sum()
        acc = correct / len(pvs)
        if acc > best_acc:
            best_acc = acc
            best_thr = thr

    # Confusion matrix at best threshold
    pred_deg = pvs < best_thr
    tp = ((pred_deg) & (is_degraded)).sum()
    fp = ((pred_deg) & (~is_degraded)).sum()
    fn = ((~pred_deg) & (is_degraded)).sum()
    tn = ((~pred_deg) & (~is_degraded)).sum()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    # Quartile analysis: is Q4 peak_v always healthier than Q1?
    pv_q1 = pvs <= np.percentile(pvs, 25)
    pv_q4 = pvs >= np.percentile(pvs, 75)
    kwh_q1_mean = float(np.mean(kwhs[pv_q1]))
    kwh_q4_mean = float(np.mean(kwhs[pv_q4]))

    threshold_results[sg] = {
        'n': len(pvs),
        'best_threshold': round(float(best_thr), 3),
        'accuracy': round(float(best_acc), 3),
        'precision': round(float(precision), 3),
        'recall': round(float(recall), 3),
        'pv_Q1_kwh_mean': round(kwh_q1_mean, 3),
        'pv_Q4_kwh_mean': round(kwh_q4_mean, 3),
        'kwh_gap_pct': round((kwh_q4_mean - kwh_q1_mean) / abs(kwh_q1_mean) * 100, 1),
    }
    print(f"  {sg}: threshold={best_thr:.3f}V, acc={best_acc:.1%}, "
          f"prec={precision:.2f}, recall={recall:.2f}, "
          f"Q1_kWh={kwh_q1_mean:.3f} vs Q4_kWh={kwh_q4_mean:.3f} "
          f"(gap={threshold_results[sg]['kwh_gap_pct']:.1f}%)", flush=True)

print(f"\n  Phase 6f done in {time.time()-t5:.0f}s", flush=True)


# ===================================================================
# Save all results
# ===================================================================
results = {
    'phase6a_bootstrap': bootstrap_results,
    'phase6b_loso': loso_results,
    'phase6b_combined_cv': round(combined_cv, 4) if combined_cv else None,
    'phase6b_normalized_cv': round(norm_cv, 4) if norm_cv else None,
    'phase6c_weights': feat_weights,
    'phase6d_voltage_stats': voltage_stats,
    'phase6d_avg_curves': avg_curves,
    'phase6d_pv_spread': pv_spread,
    'phase6d_kwh_spread': kwh_spread,
    'phase6d_pv_kwh_corr': pv_kwh_corr,
    'phase6e_holdout': holdout_results,
    'phase6f_threshold': threshold_results,
}

with open('../data/005_0225_dqdv_peak_universal_marker/data/v10_dq_phase6_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n{'='*80}", flush=True)
print(f"Phase 6 COMPLETE in {time.time()-t0:.0f}s", flush=True)
print(f"Results saved to data/v10_dq_phase6_results.json", flush=True)
print(f"{'='*80}", flush=True)
