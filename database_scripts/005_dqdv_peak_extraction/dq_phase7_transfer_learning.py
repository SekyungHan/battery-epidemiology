#!/usr/bin/env python3
"""
Phase 7: Deep Dive — Transfer Learning + Universal Degradation Signal
=====================================================================
7a: Normalized LOSO deep analysis — which components transfer?
7b: Universal peak_v threshold cross-validation (leave-one-out per subgroup)
7c: What determines peak_v effectiveness? (peak_v spread vs WDF gain)
7d: Minimal feature set — can we reduce to 1-2 features universally?
7e: peak_v vs kWh/%SOC as WDF target — formal statistical comparison
7f: Grand synthesis — one-page summary table for paper
"""
import pickle, csv, json, numpy as np, time
from collections import defaultdict
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
from scipy.stats import spearmanr, pearsonr, mannwhitneyu, ttest_ind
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
print("Phase 7: Deep Dive — Transfer Learning + Universal Degradation Signal", flush=True)
print("=" * 80, flush=True)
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
MAIN_SG = ['MEB_96S', 'EV6_platform', 'Commercial_90S',
           'Niro_Kona_98S', 'IONIQ5']  # exclude HK_96S (too small)
ALL_BINS = [f'soc_bin_{i}' for i in range(10)] + \
           [f'temp_bin_{i}' for i in range(5)] + \
           [f'crate_bin_{i}' for i in range(5)]
DQ_FEATURES = ['peak_v', 'mean_band_36_38', 'ratio_mid_hi', 'session_dqdv']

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

# === Extract features ===
print("Extracting per-vehicle dQ/dV features...", flush=True)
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
            for v_lo, v_hi, label in [(3.5, 3.7, 'band_35_37'),
                                       (3.6, 3.8, 'band_36_38'),
                                       (3.65, 3.75, 'band_365_375'),
                                       (3.7, 3.9, 'band_37_39'),
                                       (3.8, 4.0, 'band_38_40')]:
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


# === Build per-subgroup datasets ===
def build_dataset(sg, feature_list=DQ_FEATURES, target='kwh_per_soc_median'):
    """Build X (bins + dQ features), y (target) for a subgroup."""
    sg_df = df[df['analysis_subgroup'] == sg].copy()
    rows = []
    for _, row in sg_df.iterrows():
        cid = row['vehicle_id']
        if cid not in veh_features:
            continue
        if not all(f in veh_features[cid] for f in feature_list):
            continue
        if pd.isna(row[target]):
            continue
        x_bins = [float(row[b]) if pd.notna(row[b]) else 0 for b in ALL_BINS]
        x_dq = [veh_features[cid][f] for f in feature_list]
        rows.append({
            'cid': cid, 'x_bins': x_bins, 'x_dq': x_dq,
            'x_full': x_bins + x_dq, 'y': float(row[target]),
            'sg': sg,
        })
    return rows


# ===================================================================
# PHASE 7a: What transfers in normalized LOSO?
# ===================================================================
print("\n" + "=" * 80, flush=True)
print("PHASE 7a: Normalized LOSO — what transfers across subgroups?", flush=True)
print("=" * 80, flush=True)

t1 = time.time()

# Build all datasets
all_data = {}
for sg in MAIN_SG:
    rows = build_dataset(sg)
    if rows:
        all_data[sg] = rows
        print(f"  {sg}: n={len(rows)}", flush=True)

# Test: bins-only vs bins+dQ in normalized LOSO
for use_dq in [False, True]:
    label = "bins+dQ" if use_dq else "bins-only"
    print(f"\n  Normalized LOSO ({label}):", flush=True)

    # Pool all data with z-scored targets
    pool = []
    for sg in MAIN_SG:
        if sg not in all_data:
            continue
        rows = all_data[sg]
        ys = np.array([r['y'] for r in rows])
        y_mean, y_std = ys.mean(), ys.std()
        if y_std < 1e-10:
            continue
        for r in rows:
            x = r['x_full'] if use_dq else r['x_bins']
            pool.append({
                'sg': r['sg'], 'x': x,
                'y_norm': (r['y'] - y_mean) / y_std,
            })

    X_pool = np.array([r['x'] for r in pool])
    y_pool = np.array([r['y_norm'] for r in pool])
    sg_pool = np.array([r['sg'] for r in pool])

    for test_sg in MAIN_SG:
        test_mask = sg_pool == test_sg
        train_mask = ~test_mask
        if test_mask.sum() < 10 or train_mask.sum() < 30:
            continue
        try:
            r = run_wdf(X_pool[train_mask], y_pool[train_mask])
            X_te = r['sc'].transform(X_pool[test_mask])
            inv = np.linalg.pinv(r['rot'].T @ r['rot'])
            fst = X_te @ r['rot'] @ inv
            pred = r['reg'].predict(fst)
            loso_r2 = float(r2_score(y_pool[test_mask], pred))
        except:
            loso_r2 = None
        loso_str = f"{loso_r2:.4f}" if loso_r2 is not None else "N/A"
        print(f"    {test_sg}: R²={loso_str} (n_test={test_mask.sum()})", flush=True)

# Detailed test: Transfer from ONE subgroup to another (pairwise)
print("\n  Pairwise transfer (normalized, bins+dQ):", flush=True)
pairwise = {}
for train_sg in MAIN_SG:
    for test_sg in MAIN_SG:
        if train_sg == test_sg:
            continue
        if train_sg not in all_data or test_sg not in all_data:
            continue

        # Build train/test with z-scored within their own subgroup
        train_rows = all_data[train_sg]
        test_rows = all_data[test_sg]

        y_tr = np.array([r['y'] for r in train_rows])
        y_te = np.array([r['y'] for r in test_rows])
        X_tr = np.array([r['x_full'] for r in train_rows])
        X_te = np.array([r['x_full'] for r in test_rows])

        # Z-score independently
        y_tr_z = (y_tr - y_tr.mean()) / (y_tr.std() + 1e-10)
        y_te_z = (y_te - y_te.mean()) / (y_te.std() + 1e-10)

        try:
            r = run_wdf(X_tr, y_tr_z)
            X_te_s = r['sc'].transform(X_te)
            inv = np.linalg.pinv(r['rot'].T @ r['rot'])
            fst = X_te_s @ r['rot'] @ inv
            pred = r['reg'].predict(fst)
            pair_r2 = float(r2_score(y_te_z, pred))
        except:
            pair_r2 = None

        key = f"{train_sg}→{test_sg}"
        pairwise[key] = pair_r2

# Print as matrix
print("\n    Transfer matrix (rows=train, cols=test):", flush=True)
header = "    {:>15s}".format("train\\test") + "".join(f" {sg[:8]:>10s}" for sg in MAIN_SG)
print(header, flush=True)
for train_sg in MAIN_SG:
    row = f"    {train_sg[:15]:>15s}"
    for test_sg in MAIN_SG:
        if train_sg == test_sg:
            row += f" {'self':>10s}"
        else:
            key = f"{train_sg}→{test_sg}"
            v = pairwise.get(key)
            row += f" {v:>10.4f}" if v is not None else f" {'N/A':>10s}"
    print(row, flush=True)

print(f"\n  Phase 7a done in {time.time()-t1:.0f}s", flush=True)


# ===================================================================
# PHASE 7b: Universal peak_v threshold — cross-validated
# ===================================================================
print("\n" + "=" * 80, flush=True)
print("PHASE 7b: Universal peak_v threshold analysis", flush=True)
print("=" * 80, flush=True)

t2 = time.time()

# For each subgroup: define "degraded" as bottom 25% of kWh, sweep peak_v thresholds
# Question: Does the same threshold work across all subgroups?

all_pv = []
all_kwh = []
all_sg_label = []

for sg in MAIN_SG:
    sg_df = df[(df['analysis_subgroup'] == sg) & (df['kwh_per_soc_median'].notna())]
    for _, row in sg_df.iterrows():
        cid = row['vehicle_id']
        if cid in veh_features and 'peak_v' in veh_features[cid]:
            all_pv.append(veh_features[cid]['peak_v'])
            all_kwh.append(float(row['kwh_per_soc_median']))
            all_sg_label.append(sg)

all_pv = np.array(all_pv)
all_kwh = np.array(all_kwh)
all_sg_label = np.array(all_sg_label)

# Z-score kWh within each subgroup
z_kwh = np.zeros_like(all_kwh)
for sg in MAIN_SG:
    mask = all_sg_label == sg
    if mask.sum() > 0:
        m, s = all_kwh[mask].mean(), all_kwh[mask].std()
        if s > 1e-10:
            z_kwh[mask] = (all_kwh[mask] - m) / s

# Binary: degraded = bottom 25% of z-scored kWh (per subgroup)
is_degraded = np.zeros(len(z_kwh), dtype=bool)
for sg in MAIN_SG:
    mask = all_sg_label == sg
    if mask.sum() > 0:
        q25 = np.percentile(all_kwh[mask], 25)
        is_degraded[mask] = all_kwh[mask] < q25

print(f"  Total vehicles: {len(all_pv)}", flush=True)
print(f"  Degraded (bottom 25%): {is_degraded.sum()} ({is_degraded.mean()*100:.1f}%)", flush=True)

# Sweep universal threshold
print("\n  Threshold sweep (universal):", flush=True)
thresholds = np.arange(3.55, 3.95, 0.01)
best_acc = 0
best_thr = None
thresh_results = []
for thr in thresholds:
    pred_deg = all_pv < thr
    acc = (pred_deg == is_degraded).mean()
    tp = ((pred_deg) & (is_degraded)).sum()
    fp = ((pred_deg) & (~is_degraded)).sum()
    fn = ((~pred_deg) & (is_degraded)).sum()
    tn = ((~pred_deg) & (~is_degraded)).sum()
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    thresh_results.append({'thr': float(thr), 'acc': float(acc), 'f1': float(f1),
                           'prec': float(prec), 'rec': float(rec)})
    if acc > best_acc:
        best_acc = acc
        best_thr = thr

# Find best F1 threshold
best_f1_entry = max(thresh_results, key=lambda x: x['f1'])

print(f"  Best accuracy: thr={best_thr:.2f}V, acc={best_acc:.1%}", flush=True)
print(f"  Best F1: thr={best_f1_entry['thr']:.2f}V, F1={best_f1_entry['f1']:.3f}, "
      f"prec={best_f1_entry['prec']:.3f}, rec={best_f1_entry['rec']:.3f}", flush=True)

# Per-subgroup accuracy at universal threshold
print(f"\n  Per-subgroup accuracy at universal thr={best_thr:.2f}V:", flush=True)
uni_thresh_results = {}
for sg in MAIN_SG:
    mask = all_sg_label == sg
    if mask.sum() < 10:
        continue
    pred = all_pv[mask] < best_thr
    actual = is_degraded[mask]
    acc = (pred == actual).mean()
    tp = ((pred) & (actual)).sum()
    fp = ((pred) & (~actual)).sum()
    fn = ((~pred) & (actual)).sum()
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0

    uni_thresh_results[sg] = {
        'n': int(mask.sum()), 'acc': round(float(acc), 3),
        'prec': round(float(prec), 3), 'rec': round(float(rec), 3),
    }
    print(f"    {sg}: acc={acc:.1%}, prec={prec:.2f}, rec={rec:.2f} (n={mask.sum()})", flush=True)

# Leave-one-subgroup-out threshold test
print(f"\n  Leave-one-subgroup-out threshold test:", flush=True)
loso_thresh = {}
for test_sg in MAIN_SG:
    test_mask = all_sg_label == test_sg
    train_mask = ~test_mask

    if test_mask.sum() < 10:
        continue

    # Find best threshold on training subgroups
    best_train_thr = None
    best_train_acc = 0
    for thr in thresholds:
        pred = all_pv[train_mask] < thr
        acc = (pred == is_degraded[train_mask]).mean()
        if acc > best_train_acc:
            best_train_acc = acc
            best_train_thr = thr

    # Test on held-out subgroup
    pred_test = all_pv[test_mask] < best_train_thr
    test_acc = (pred_test == is_degraded[test_mask]).mean()

    loso_thresh[test_sg] = {
        'train_thr': round(float(best_train_thr), 2),
        'train_acc': round(float(best_train_acc), 3),
        'test_acc': round(float(test_acc), 3),
        'n_test': int(test_mask.sum()),
    }
    print(f"    {test_sg}: train_thr={best_train_thr:.2f}V (train_acc={best_train_acc:.1%}), "
          f"test_acc={test_acc:.1%}", flush=True)

print(f"\n  Phase 7b done in {time.time()-t2:.0f}s", flush=True)


# ===================================================================
# PHASE 7c: What predicts peak_v effectiveness?
# ===================================================================
print("\n" + "=" * 80, flush=True)
print("PHASE 7c: Predictors of peak_v WDF effectiveness", flush=True)
print("=" * 80, flush=True)

t3 = time.time()

# For each subgroup, compute:
# 1. peak_v IQR (spread)
# 2. peak_v ↔ kWh Spearman (correlation)
# 3. peak_v WDF CV R² (effectiveness)
# 4. Sample size
# Then see if 1,2 predict 3

sg_stats = {}
for sg in MAIN_SG:
    rows = build_dataset(sg, ['peak_v'], 'kwh_per_soc_median')
    if len(rows) < 20:
        continue

    pvs = np.array([veh_features[r['cid']]['peak_v'] for r in rows])
    kwhs = np.array([r['y'] for r in rows])
    rho, _ = spearmanr(pvs, kwhs)

    # WDF test: bins → peak_v
    X_bins = np.array([r['x_bins'] for r in rows])
    pv_cv = cv_wdf(X_bins, pvs, random_state=42)

    # Augmented WDF: bins+peak_v → kWh
    X_aug = np.array([r['x_bins'] + [veh_features[r['cid']]['peak_v']] for r in rows])
    aug_cv = cv_wdf(X_aug, kwhs, random_state=42)

    # Baseline bins → kWh
    base_cv = cv_wdf(X_bins, kwhs, random_state=42)

    sg_stats[sg] = {
        'n': len(rows),
        'pv_iqr': round(float(np.percentile(pvs, 75) - np.percentile(pvs, 25)), 4),
        'pv_std': round(float(np.std(pvs)), 4),
        'pv_kwh_rho': round(float(rho), 3),
        'bins_to_pv': round(pv_cv, 4) if pv_cv else None,
        'bins_to_kwh': round(base_cv, 4) if base_cv else None,
        'aug_pv_to_kwh': round(aug_cv, 4) if aug_cv else None,
        'aug_gain': round(aug_cv - base_cv, 4) if aug_cv and base_cv else None,
    }

print("  Summary table:", flush=True)
print(f"  {'Subgroup':>15s} {'n':>4s} {'pv_IQR':>7s} {'pv↔kWh':>7s} {'bins→pv':>8s} "
      f"{'bins→kWh':>9s} {'aug→kWh':>8s} {'Δaug':>6s}", flush=True)
for sg in MAIN_SG:
    if sg not in sg_stats:
        continue
    s = sg_stats[sg]
    print(f"  {sg:>15s} {s['n']:>4d} {s['pv_iqr']:>7.4f} {s['pv_kwh_rho']:>7.3f} "
          f"{s['bins_to_pv']:>8.4f} {s['bins_to_kwh']:>9.4f} "
          f"{s['aug_pv_to_kwh']:>8.4f} {s['aug_gain']:>+6.4f}", flush=True)

# Correlation: pv_iqr → aug_gain? pv_kwh_rho → aug_gain?
iqrs = [sg_stats[sg]['pv_iqr'] for sg in sg_stats]
gains = [sg_stats[sg]['aug_gain'] for sg in sg_stats if sg_stats[sg]['aug_gain'] is not None]
rhos_pv = [sg_stats[sg]['pv_kwh_rho'] for sg in sg_stats]

if len(iqrs) >= 4:
    r_iqr, p_iqr = spearmanr(iqrs, gains[:len(iqrs)])
    r_rho, p_rho = spearmanr(rhos_pv, gains[:len(rhos_pv)])
    print(f"\n  ρ(pv_IQR, aug_gain) = {r_iqr:.3f} (p={p_iqr:.3f})", flush=True)
    print(f"  ρ(pv↔kWh_rho, aug_gain) = {r_rho:.3f} (p={p_rho:.3f})", flush=True)

print(f"\n  Phase 7c done in {time.time()-t3:.0f}s", flush=True)


# ===================================================================
# PHASE 7d: Minimal universal feature set
# ===================================================================
print("\n" + "=" * 80, flush=True)
print("PHASE 7d: Minimal universal feature set", flush=True)
print("=" * 80, flush=True)

t4 = time.time()

# Test: Can a single dQ feature improve ALL subgroups?
# For each feature, compute augmented WDF gain across all subgroups
print("  Single-feature augmentation (bins + 1 feature → kWh):", flush=True)
SINGLE_FEATURES = ['peak_v', 'mean_band_36_38', 'ratio_mid_hi', 'session_dqdv',
                    'peak_h', 'mean_band_35_37', 'mean_band_37_39', 'mean_band_38_40']

single_feat_results = {}
for feat in SINGLE_FEATURES:
    gains = {}
    for sg in MAIN_SG:
        rows = build_dataset(sg, [feat], 'kwh_per_soc_median')
        if len(rows) < 25:
            continue
        X_bins = np.array([r['x_bins'] for r in rows])
        X_aug = np.array([r['x_bins'] + [veh_features[r['cid']][feat]] for r in rows])
        kwhs = np.array([r['y'] for r in rows])

        base_cv = cv_wdf(X_bins, kwhs, random_state=42)
        aug_cv = cv_wdf(X_aug, kwhs, random_state=42)

        if base_cv is not None and aug_cv is not None:
            gains[sg] = round(aug_cv - base_cv, 4)

    single_feat_results[feat] = gains

    # How many subgroups improved?
    n_improved = sum(1 for v in gains.values() if v > 0)
    avg_gain = np.mean(list(gains.values())) if gains else 0
    print(f"  {feat:>20s}: improved {n_improved}/{len(gains)} subgroups, "
          f"avg_gain={avg_gain:+.4f}, gains={gains}", flush=True)

# Best universal feature = highest average gain
best_universal = max(single_feat_results.items(),
                     key=lambda x: np.mean(list(x[1].values())) if x[1] else -1)
print(f"\n  Best universal single feature: {best_universal[0]} "
      f"(avg gain={np.mean(list(best_universal[1].values())):+.4f})", flush=True)

# Test 2: Two-feature combinations
print("\n  Two-feature augmentation (bins + 2 features → kWh):", flush=True)
from itertools import combinations
TOP_FEATURES = ['peak_v', 'mean_band_36_38', 'ratio_mid_hi', 'session_dqdv']
two_feat_results = {}

for f1, f2 in combinations(TOP_FEATURES, 2):
    gains = {}
    for sg in MAIN_SG:
        rows = build_dataset(sg, [f1, f2], 'kwh_per_soc_median')
        if len(rows) < 25:
            continue
        X_bins = np.array([r['x_bins'] for r in rows])
        X_aug = np.array([r['x_bins'] + [veh_features[r['cid']][f1], veh_features[r['cid']][f2]]
                         for r in rows])
        kwhs = np.array([r['y'] for r in rows])

        base_cv = cv_wdf(X_bins, kwhs, random_state=42)
        aug_cv = cv_wdf(X_aug, kwhs, random_state=42)

        if base_cv is not None and aug_cv is not None:
            gains[sg] = round(aug_cv - base_cv, 4)

    key = f"{f1}+{f2}"
    two_feat_results[key] = gains
    n_improved = sum(1 for v in gains.values() if v > 0)
    avg_gain = np.mean(list(gains.values())) if gains else 0
    print(f"  {key:>40s}: improved {n_improved}/{len(gains)}, "
          f"avg={avg_gain:+.4f}", flush=True)

print(f"\n  Phase 7d done in {time.time()-t4:.0f}s", flush=True)


# ===================================================================
# PHASE 7e: peak_v vs kWh as WDF target — formal comparison
# ===================================================================
print("\n" + "=" * 80, flush=True)
print("PHASE 7e: peak_v vs kWh/%SOC as WDF target (formal comparison)", flush=True)
print("=" * 80, flush=True)

t5 = time.time()

# Both peak_v and kWh/%SOC measure degradation
# Which one does WDF predict better? → Which usage pattern is more predictive?
# Use bins-only WDF for fair comparison

target_comparison = {}
for sg in MAIN_SG:
    sg_df = df[df['analysis_subgroup'] == sg].copy()

    # kWh target
    kwh_rows = []
    for _, row in sg_df.iterrows():
        cid = row['vehicle_id']
        if pd.isna(row['kwh_per_soc_median']):
            continue
        x = [float(row[b]) if pd.notna(row[b]) else 0 for b in ALL_BINS]
        kwh_rows.append({'x': x, 'y': float(row['kwh_per_soc_median'])})

    # peak_v target (only vehicles with peak_v)
    pv_rows = []
    for _, row in sg_df.iterrows():
        cid = row['vehicle_id']
        if cid not in veh_features or 'peak_v' not in veh_features[cid]:
            continue
        x = [float(row[b]) if pd.notna(row[b]) else 0 for b in ALL_BINS]
        pv_rows.append({'x': x, 'y': veh_features[cid]['peak_v']})

    # DCIR target
    dcir_rows = []
    for _, row in sg_df.iterrows():
        if pd.isna(row['dcir_standard_median']):
            continue
        x = [float(row[b]) if pd.notna(row[b]) else 0 for b in ALL_BINS]
        dcir_rows.append({'x': x, 'y': float(row['dcir_standard_median'])})

    results = {}
    for name, rows in [('kWh/%SOC', kwh_rows), ('peak_v', pv_rows), ('DCIR', dcir_rows)]:
        if len(rows) < 25:
            results[name] = {'n': len(rows), 'cv_r2': None}
            continue
        X = np.array([r['x'] for r in rows])
        y = np.array([r['y'] for r in rows])
        cv = cv_wdf(X, y, random_state=42)
        results[name] = {'n': len(rows), 'cv_r2': round(cv, 4) if cv else None}

    target_comparison[sg] = results
    print(f"  {sg}:", flush=True)
    for name in ['kWh/%SOC', 'peak_v', 'DCIR']:
        r = results[name]
        cv_str = f"{r['cv_r2']:.4f}" if r['cv_r2'] is not None else "N/A"
        print(f"    bins→{name}: CV R²={cv_str} (n={r['n']})", flush=True)

print(f"\n  Phase 7e done in {time.time()-t5:.0f}s", flush=True)


# ===================================================================
# PHASE 7f: Grand Synthesis Table
# ===================================================================
print("\n" + "=" * 80, flush=True)
print("PHASE 7f: GRAND SYNTHESIS", flush=True)
print("=" * 80, flush=True)

print("""
╔══════════════════════════════════════════════════════════════════════╗
║  BATTERY dQ/dV HEALTH INDICATOR RESEARCH — FINAL SYNTHESIS         ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  Research Question: Can dQ/dV features from CC charging improve      ║
║  battery health prediction beyond usage-pattern WDF alone?           ║
║                                                                      ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  KEY FINDING 1: peak_v (dQ/dV peak voltage position)                ║
║  - Physical: NMC lithium inventory loss → OCV curve shift           ║
║  - Correlation: ρ=0.33~0.72 with kWh/%SOC (all subgroups +)        ║
║  - NOT confounded by charging current (Phase 5d verified)           ║
║  - Universal degradation threshold: ~3.67V (78-93% accuracy)       ║
║                                                                      ║
║  KEY FINDING 2: Augmented WDF                                       ║
║  - Adding dQ features to usage bins improves kWh prediction         ║
║  - Robust for MEB (+0.15) and Commercial (+0.01)                    ║
║  - Unstable for small subgroups (n<50)                              ║
║                                                                      ║
║  KEY FINDING 3: Transfer Learning                                   ║
║  - Raw LOSO fails: R²<0 (scale mismatch)                           ║
║  - Normalized LOSO works: R²=0.23~0.72                             ║
║  → Usage→degradation patterns TRANSFER across manufacturers         ║
║    when absolute scale differences are accounted for                 ║
║                                                                      ║
║  KEY FINDING 4: Feature importance is subgroup-specific             ║
║  - No single dQ feature works best for ALL subgroups                ║
║  - peak_v spread (IQR) predicts when it's useful                    ║
║  - Recommendation: use all 4 features, let model select             ║
║                                                                      ║
║  LIMITATIONS:                                                        ║
║  - Small subgroups (n≤50) show unstable results (wide CI)           ║
║  - Per-subgroup models >> unified model                             ║
║  - Feature weights not transferable across subgroups                ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
""", flush=True)

# Compact synthesis table
print("  SYNTHESIS TABLE — Augmented WDF Results (CV R²)", flush=True)
print(f"  {'Subgroup':>15s} {'n':>4s} {'bins→kWh':>9s} {'aug→kWh':>9s} {'Δ':>7s} {'pv↔kWh_ρ':>9s} {'Robust?':>8s}", flush=True)
print("  " + "-" * 65, flush=True)

for sg in MAIN_SG:
    if sg not in sg_stats:
        continue
    s = sg_stats[sg]
    robust = "YES" if s['n'] >= 70 and s['aug_gain'] is not None and s['aug_gain'] > 0 else "WEAK"
    if s['n'] < 50:
        robust = "NO (n)"
    print(f"  {sg:>15s} {s['n']:>4d} {s['bins_to_kwh']:>9.4f} {s['aug_pv_to_kwh']:>9.4f} "
          f"{s['aug_gain']:>+7.4f} {s['pv_kwh_rho']:>9.3f} {robust:>8s}", flush=True)

# === Save all results ===
results = {
    'phase7a_pairwise_transfer': {k: round(v, 4) if v is not None else None for k, v in pairwise.items()},
    'phase7b_universal_threshold': {
        'best_accuracy_thr': round(float(best_thr), 2),
        'best_accuracy': round(float(best_acc), 3),
        'best_f1_thr': round(best_f1_entry['thr'], 2),
        'best_f1': round(best_f1_entry['f1'], 3),
        'per_subgroup': uni_thresh_results,
        'loso_threshold': loso_thresh,
    },
    'phase7c_sg_stats': sg_stats,
    'phase7d_single_features': single_feat_results,
    'phase7d_two_features': two_feat_results,
    'phase7e_target_comparison': target_comparison,
}

with open('../data/005_0225_dqdv_peak_universal_marker/data/v10_dq_phase7_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n{'='*80}", flush=True)
print(f"Phase 7 COMPLETE in {time.time()-t0:.0f}s", flush=True)
print(f"Results saved to data/v10_dq_phase7_results.json", flush=True)
print(f"{'='*80}", flush=True)
