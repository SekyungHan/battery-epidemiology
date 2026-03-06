#!/usr/bin/env python3
"""
Approach F: dQ/dV peak analysis from slow-charge sessions.

Idea: Instead of integrating dQ in a fixed voltage window,
extract features from the dQ/dV curve during slow CC charging:
- Peak height (capacity at OCV plateau transitions)
- Peak position (voltage of max dQ/dV)
- Peak width (FWHM)

Also try:
- Full-session total_dQ/total_dV as simple capacity proxy
- Ratio of dQ in wide window vs narrow window

These should correlate with capacity degradation.
"""
import pickle, csv, json, numpy as np, sys
from collections import defaultdict
from scipy.signal import savgol_filter
from scipy.interpolate import interp1d
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import pandas as pd

# Load cached dQ profiles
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
             'HK_96S', 'Niro_Kona_98S', 'IONIQ5']

ALL_BINS = [f'soc_bin_{i}' for i in range(10)] + \
           [f'temp_bin_{i}' for i in range(5)] + \
           [f'crate_bin_{i}' for i in range(5)]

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

def wdf_test(dq_values, sg_name, approach_name, df):
    sg_df = df[df['analysis_subgroup'] == sg_name].copy()
    sg_df['target'] = sg_df['vehicle_id'].map(dq_values)
    gdf = sg_df[sg_df['target'].notna()].dropna(subset=ALL_BINS)
    if len(gdf) < 25:
        print(f'  {sg_name}/{approach_name}: n={len(gdf)}, skip')
        return None
    X = gdf[ALL_BINS].fillna(0).values
    y = gdf['target'].values
    y_cv = float(np.std(y) / np.mean(y) * 100) if abs(np.mean(y)) > 1e-10 else 0
    try:
        r = run_wdf(X, y)
        cv = cv_wdf(X, y)
        print(f'  {sg_name}/{approach_name}: n={len(gdf)}, R2={r["r2"]:.3f}, '
              f'CV_R2={cv:.3f}, y_CV={y_cv:.1f}%')
        return {'n': len(gdf), 'r2': round(r['r2'], 4),
                'cv_r2': round(cv, 4) if cv else None, 'y_cv': round(y_cv, 1)}
    except Exception as e:
        print(f'  {sg_name}/{approach_name}: ERROR {e}')
        return None


# === Approach F1: Full-session dQ/dV (total charge / total voltage range) ===
print("=" * 70)
print("Approach F1: Full-session total_dQ / total_dV")
print("=" * 70)

# Each profile has v (voltage array) and q (cumulative charge array)
# total_dQ = q[-1] - q[0], total_dV = v[-1] - v[0]
# dQ/dV = total_dQ / total_dV ≈ average differential capacity

f1_vals = {}
for sg in SUBGROUPS:
    sg_cids = [c for c, s in vehicles.items() if s == sg and c in all_profiles]
    veh_dqdv = {}
    for cid in sg_cids:
        session_ratios = []
        for p in all_profiles[cid]:
            v, q = p['v'], p['q']
            dv = v[-1] - v[0]
            dq = q[-1] - q[0]
            if dv > 0.02 and dq > 0.1:  # minimum thresholds
                session_ratios.append(dq / dv)
        if len(session_ratios) >= 3:
            veh_dqdv[cid] = float(np.median(session_ratios))
    f1_vals[sg] = veh_dqdv
    print(f"  {sg}: {len(veh_dqdv)} vehicles with session dQ/dV")


# === Approach F2: dQ/dV at specific voltage (peak region) ===
print("\n" + "=" * 70)
print("Approach F2: dQ/dV at specific voltages (peak analysis)")
print("=" * 70)

# For each profile, compute dQ/dV curve, find the peak
# NMC cells typically have dQ/dV peaks around 3.6-3.8V

def compute_dqdv_features(v, q, v_grid_step=0.005):
    """Compute dQ/dV on a regular voltage grid."""
    if len(v) < 10 or v[-1] - v[0] < 0.05:
        return None

    # Interpolate to regular grid
    v_grid = np.arange(v[0] + 0.01, v[-1] - 0.01, v_grid_step)
    if len(v_grid) < 10:
        return None

    try:
        f = interp1d(v, q, kind='linear')
        q_grid = f(v_grid)
    except:
        return None

    # dQ/dV = numerical derivative
    dqdv = np.diff(q_grid) / np.diff(v_grid)
    v_mid = (v_grid[:-1] + v_grid[1:]) / 2

    if len(dqdv) < 5:
        return None

    # Smooth dQ/dV
    win = min(11, len(dqdv) - 1)
    if win < 5:
        return None
    if win % 2 == 0:
        win -= 1
    try:
        dqdv_smooth = savgol_filter(dqdv, win, 2)
    except:
        dqdv_smooth = dqdv

    # Peak features
    peak_idx = np.argmax(dqdv_smooth)
    peak_v = float(v_mid[peak_idx])
    peak_h = float(dqdv_smooth[peak_idx])

    # Mean dQ/dV in 3.6-3.8V (common NMC plateau)
    mask_36_38 = (v_mid >= 3.6) & (v_mid <= 3.8)
    mean_dqdv_plateau = float(np.mean(dqdv_smooth[mask_36_38])) if mask_36_38.sum() > 3 else None

    # Total area under dQ/dV = total dQ
    total_dq = float(np.trapz(dqdv_smooth, v_mid))

    return {
        'peak_v': peak_v,
        'peak_h': peak_h,
        'mean_plateau': mean_dqdv_plateau,
        'total_dq': total_dq,
    }

f2_peak_h = {}  # peak height
f2_mean_plateau = {}  # mean dQ/dV at 3.6-3.8V

for sg in SUBGROUPS:
    sg_cids = [c for c, s in vehicles.items() if s == sg and c in all_profiles]
    veh_peaks = defaultdict(list)
    veh_plateaus = defaultdict(list)

    for cid in sg_cids:
        for p in all_profiles[cid]:
            feat = compute_dqdv_features(p['v'], p['q'])
            if feat:
                veh_peaks[cid].append(feat['peak_h'])
                if feat['mean_plateau'] is not None:
                    veh_plateaus[cid].append(feat['mean_plateau'])

    sg_peaks = {}
    sg_plat = {}
    for cid, vals in veh_peaks.items():
        if len(vals) >= 3:
            sg_peaks[cid] = float(np.median(vals))
    for cid, vals in veh_plateaus.items():
        if len(vals) >= 3:
            sg_plat[cid] = float(np.median(vals))

    f2_peak_h[sg] = sg_peaks
    f2_mean_plateau[sg] = sg_plat
    print(f"  {sg}: {len(sg_peaks)} peak_h, {len(sg_plat)} mean_plateau vehicles")


# === Approach F3: Wide window dQ (entire session range) vs narrow ===
print("\n" + "=" * 70)
print("Approach F3: Ratio-based dQ (wide/narrow window ratio)")
print("=" * 70)

# For each vehicle, compute dQ in a wide common window and a narrow window
# The ratio might normalize for current variation

def dq_in_window(v, q, v_lo, v_hi):
    if v[0] > v_lo or v[-1] < v_hi:
        return None
    try:
        f = interp1d(v, q, kind='linear')
        dq = float(f(v_hi) - f(v_lo))
        return dq if dq > 0.001 else None
    except:
        return None

# Find common windows per subgroup
def get_common_window(profiles_dict, cids, coverage=0.8):
    veh_ranges = {}
    for cid in cids:
        if cid not in profiles_dict or not profiles_dict[cid]:
            continue
        vmins = [p['v'].min() for p in profiles_dict[cid]]
        vmaxs = [p['v'].max() for p in profiles_dict[cid]]
        veh_ranges[cid] = (min(vmins), max(vmaxs))
    valid = list(veh_ranges.keys())
    if len(valid) < 3:
        return None, None, []
    n_cutoff = max(1, int(len(valid) * (1 - coverage)))
    sorted_los = sorted([r[0] for r in veh_ranges.values()])
    sorted_his = sorted([r[1] for r in veh_ranges.values()], reverse=True)
    lo = sorted_los[-1 - n_cutoff] if len(sorted_los) > n_cutoff else sorted_los[-1]
    hi = sorted_his[n_cutoff] if len(sorted_his) > n_cutoff else sorted_his[0]
    return lo, hi, valid

f3_wide = {}
f3_ratio = {}

for sg in SUBGROUPS:
    sg_cids = [c for c, s in vehicles.items() if s == sg and c in all_profiles and all_profiles[c]]
    lo, hi, valid = get_common_window(all_profiles, sg_cids)
    if lo is None or hi - lo < 0.1:
        print(f"  {sg}: common range too narrow")
        continue

    # Wide window: full common range
    # Narrow window: center 60mV
    v_mid = (lo + hi) / 2
    v_lo_narrow = round(v_mid - 0.03, 4)
    v_hi_narrow = round(v_mid + 0.03, 4)

    print(f"  {sg}: common window {lo:.3f}-{hi:.3f}V "
          f"(wide={hi-lo:.3f}V, narrow={v_lo_narrow:.3f}-{v_hi_narrow:.3f}V)")

    veh_wide = {}
    veh_ratio = {}
    for cid in sg_cids:
        wide_dqs = []
        narrow_dqs = []
        ratios = []
        for p in all_profiles[cid]:
            dq_w = dq_in_window(p['v'], p['q'], lo, hi)
            dq_n = dq_in_window(p['v'], p['q'], v_lo_narrow, v_hi_narrow)
            if dq_w is not None:
                wide_dqs.append(dq_w)
            if dq_w is not None and dq_n is not None and dq_n > 0.01:
                ratios.append(dq_w / dq_n)
        if len(wide_dqs) >= 3:
            veh_wide[cid] = float(np.median(wide_dqs))
        if len(ratios) >= 3:
            veh_ratio[cid] = float(np.median(ratios))

    f3_wide[sg] = veh_wide
    f3_ratio[sg] = veh_ratio
    print(f"    {len(veh_wide)} wide, {len(veh_ratio)} ratio vehicles")


# === WDF tests ===
print("\n" + "=" * 70)
print("WDF RESULTS")
print("=" * 70)

df = pd.read_csv('../data/000_0218_dataset_construction/data/v10_merged.csv')

results = {}
for sg in SUBGROUPS:
    print(f"\n--- {sg} ---")
    sg_results = {}

    # F1: session dQ/dV
    r = wdf_test(f1_vals.get(sg, {}), sg, 'F1_session_dQdV', df)
    if r: sg_results['F1_session_dQdV'] = r

    # F2: peak height
    r = wdf_test(f2_peak_h.get(sg, {}), sg, 'F2_peak_h', df)
    if r: sg_results['F2_peak_h'] = r

    # F2b: mean plateau
    r = wdf_test(f2_mean_plateau.get(sg, {}), sg, 'F2_plateau', df)
    if r: sg_results['F2_plateau'] = r

    # F3: wide window dQ
    r = wdf_test(f3_wide.get(sg, {}), sg, 'F3_wide_dQ', df)
    if r: sg_results['F3_wide_dQ'] = r

    # F3b: wide/narrow ratio
    r = wdf_test(f3_ratio.get(sg, {}), sg, 'F3_ratio', df)
    if r: sg_results['F3_ratio'] = r

    # Reference: kWh/%SOC
    sg_df = df[df['analysis_subgroup'] == sg]
    mask = sg_df['kwh_per_soc_median'].notna() & (sg_df['kwh_per_soc_median'] > 0)
    gdf = sg_df[mask].dropna(subset=ALL_BINS)
    if len(gdf) >= 25:
        X = gdf[ALL_BINS].fillna(0).values
        y = gdf['kwh_per_soc_median'].values
        try:
            r = run_wdf(X, y)
            cv = cv_wdf(X, y)
            sg_results['kwh/%SOC'] = {
                'n': len(gdf), 'r2': round(r['r2'], 4),
                'cv_r2': round(cv, 4) if cv else None
            }
            print(f'  {sg}/kwh/%SOC: n={len(gdf)}, R2={r["r2"]:.3f}, CV_R2={cv:.3f}')
        except:
            pass

    results[sg] = sg_results

# Summary
print("\n" + "=" * 70)
print("SUMMARY: CV R²")
print("=" * 70)

approaches = ['F1_session_dQdV', 'F2_peak_h', 'F2_plateau', 'F3_wide_dQ', 'F3_ratio', 'kwh/%SOC']
header = f"{'Subgroup':<18}"
for a in approaches:
    header += f" {a:>16}"
print(header)
print('-' * len(header))

for sg in SUBGROUPS:
    line = f"{sg:<18}"
    for a in approaches:
        if a in results.get(sg, {}):
            cv = results[sg][a].get('cv_r2')
            n = results[sg][a].get('n', 0)
            if cv is not None:
                line += f" {cv:>10.3f} n={n:<3}"
            else:
                line += f" {'N/A':>16}"
        else:
            line += f" {'-':>16}"
    print(line)

# Save
with open('../data/005_0225_dqdv_peak_universal_marker/data/v10_dqdv_peak_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("\nSaved to data/v10_dqdv_peak_results.json")
