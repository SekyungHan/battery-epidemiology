#!/usr/bin/env python3
"""
v12_ground_truth.py — Ground truth validation of narrow-window dQ methodology.

Validates that narrow-window dQ measurements (0.1V/cell) preserve vehicle capacity
ranking by comparing them with COMMON wide-window dQ (0.35V/cell).

Key improvement over v1: both "wide" and "narrow" dQ use FIXED voltage windows,
so the comparison isn't confounded by session extent (charging range).

Wide window:  0.35V/cell → closer to actual capacity test
Narrow window: 0.10V/cell → our paper's standard methodology

If Spearman ρ(wide_dQ, narrow_dQ) is high, our narrow-window method captures
the same capacity differences as a more comprehensive measurement.
"""

import csv
import json
import time
import sys
import numpy as np
from scipy import stats
import psycopg2

# ── Config ────────────────────────────────────────────────────────────────────

SUBGROUP_CONFIG = {
    "EV6_platform":   {"cell_count": 192,
                       "wide_lo": 3.50, "wide_hi": 3.75,   # 0.25V common window
                       "narrow_lo": 3.60, "narrow_hi": 3.70},  # 0.10V standard
    "IONIQ5":         {"cell_count": 180,
                       "wide_lo": 3.50, "wide_hi": 3.75,
                       "narrow_lo": 3.60, "narrow_hi": 3.70},
    "Commercial_90S": {"cell_count": 90,
                       "wide_lo": 3.50, "wide_hi": 3.77,   # slightly wider for 90S
                       "narrow_lo": 3.60, "narrow_hi": 3.72},
    "Niro_Kona_98S":  {"cell_count": 98,
                       "wide_lo": 3.50, "wide_hi": 3.75,
                       "narrow_lo": 3.60, "narrow_hi": 3.70},
    "MEB_96S":        {"cell_count": 96,
                       "wide_lo": 3.50, "wide_hi": 3.77,
                       "narrow_lo": 3.60, "narrow_hi": 3.72},
}

MAX_VEHICLES_PER_SUBGROUP = 30
MIN_SESSION_POINTS = 100        # relaxed from 300 (we filter by voltage window anyway)
MIN_SESSION_DURATION_SEC = 300  # 5 min
MAX_CURRENT_CV = 0.30
SESSION_GAP_SEC = 300
CURRENT_LO = 3.0
CURRENT_HI = 50.0
MIN_QUALIFYING_SESSIONS = 2    # need at least 2 sessions for reliable median
MIN_DQ = 1.0                   # minimum 1 Ah in window to be valid

# ── DB ────────────────────────────────────────────────────────────────────────

def get_conn():
    conn = psycopg2.connect(
        host='DB_HOST', port=DB_PORT, dbname="evcheck_test",
        user='DB_USER', password='DB_PASSWORD'
    )
    conn.autocommit = True
    return conn

# ── Load vehicles ─────────────────────────────────────────────────────────────

def load_vehicles(csv_path="data/v10_merged.csv"):
    vehicles = {}
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            sg = row["analysis_subgroup"]
            if sg in SUBGROUP_CONFIG:
                vehicles.setdefault(sg, []).append(row["vehicle_id"])
    return vehicles

# ── Session extraction ────────────────────────────────────────────────────────

def extract_cc_sessions(conn, vehicle_id, cell_count):
    cur = conn.cursor()
    cur.execute("""
        SELECT "timestamp", pack_v, current, sac
        FROM add_records
        WHERE vehicle_id = %s
          AND chg_state = 1
          AND current BETWEEN %s AND %s
        ORDER BY "timestamp"
    """, (vehicle_id, CURRENT_LO, CURRENT_HI))

    rows = cur.fetchall()
    cur.close()

    if not rows:
        return []

    # Split into sessions by time gap
    sessions = []
    current_session = []
    prev_ts = None

    for ts, pv, cur_val, sac in rows:
        if pv is None or cur_val is None or sac is None:
            continue
        if prev_ts is not None and (ts - prev_ts).total_seconds() > SESSION_GAP_SEC:
            if current_session:
                sessions.append(current_session)
            current_session = []
        current_session.append((ts, float(pv), float(cur_val), float(sac)))
        prev_ts = ts

    if current_session:
        sessions.append(current_session)

    # Filter sessions
    valid = []
    for s in sessions:
        if len(s) < MIN_SESSION_POINTS:
            continue
        duration = (s[-1][0] - s[0][0]).total_seconds()
        if duration < MIN_SESSION_DURATION_SEC:
            continue

        currents = np.array([r[2] for r in s])
        if np.mean(currents) <= 0:
            continue
        if np.std(currents) / np.mean(currents) > MAX_CURRENT_CV:
            continue

        pack_vs = np.array([r[1] for r in s])
        cell_vs = pack_vs / cell_count
        sacs = np.array([r[3] for r in s])

        valid.append({
            "cell_v": cell_vs,
            "sac": sacs,
            "min_cv": np.min(cell_vs),
            "max_cv": np.max(cell_vs),
        })

    return valid


def compute_window_dq(session, v_lo, v_hi):
    """Compute dQ (SAC range) within a specific voltage window.
    Returns None if session doesn't fully traverse the window."""
    cell_v = session["cell_v"]
    sac = session["sac"]

    # Session must fully traverse the window
    if np.min(cell_v) > v_lo or np.max(cell_v) < v_hi:
        return None

    mask = (cell_v >= v_lo) & (cell_v <= v_hi)
    n_in_window = np.sum(mask)
    if n_in_window < 5:
        return None

    sac_window = sac[mask]
    dq = np.max(sac_window) - np.min(sac_window)

    if dq < MIN_DQ:
        return None

    return float(dq)


def process_vehicle(conn, vehicle_id, cfg):
    """Process one vehicle: extract sessions, compute both window dQs."""
    sessions = extract_cc_sessions(conn, vehicle_id, cfg["cell_count"])
    if not sessions:
        return None

    wide_dqs = []
    narrow_dqs = []

    for s in sessions:
        # Both windows must be valid for this session
        w = compute_window_dq(s, cfg["wide_lo"], cfg["wide_hi"])
        n = compute_window_dq(s, cfg["narrow_lo"], cfg["narrow_hi"])

        if w is not None and n is not None:
            wide_dqs.append(w)
            narrow_dqs.append(n)

    if len(wide_dqs) < MIN_QUALIFYING_SESSIONS:
        return None

    return {
        "wide_dq_median": float(np.median(wide_dqs)),
        "narrow_dq_median": float(np.median(narrow_dqs)),
        "wide_dq_iqr": float(np.percentile(wide_dqs, 75) - np.percentile(wide_dqs, 25)),
        "narrow_dq_iqr": float(np.percentile(narrow_dqs, 75) - np.percentile(narrow_dqs, 25)),
        "n_sessions": len(wide_dqs),
    }


def analyze_subgroup(conn, subgroup, vehicle_ids, cfg):
    print(f"\n{'='*60}")
    print(f"Subgroup: {subgroup} ({len(vehicle_ids)} vehicles)")
    print(f"  Wide window:   {cfg['wide_lo']}-{cfg['wide_hi']} V/cell ({cfg['wide_hi']-cfg['wide_lo']:.2f}V)")
    print(f"  Narrow window: {cfg['narrow_lo']}-{cfg['narrow_hi']} V/cell ({cfg['narrow_hi']-cfg['narrow_lo']:.2f}V)")
    print(f"{'='*60}")

    rng = np.random.RandomState(42)
    sampled = list(vehicle_ids)
    rng.shuffle(sampled)
    sampled = sampled[:MAX_VEHICLES_PER_SUBGROUP * 4]

    results = []
    skipped = 0
    for cid in sampled:
        if len(results) >= MAX_VEHICLES_PER_SUBGROUP:
            break
        t0 = time.time()
        res = process_vehicle(conn, cid, cfg)
        elapsed = time.time() - t0

        if res is not None:
            res["vehicle_id"] = cid
            results.append(res)
            print(f"  [{len(results):2d}/{MAX_VEHICLES_PER_SUBGROUP}] {cid}: "
                  f"wide={res['wide_dq_median']:.1f} Ah (IQR={res['wide_dq_iqr']:.1f}), "
                  f"narrow={res['narrow_dq_median']:.1f} Ah (IQR={res['narrow_dq_iqr']:.1f}), "
                  f"{res['n_sessions']} sessions ({elapsed:.1f}s)")
        else:
            skipped += 1

    print(f"  Skipped: {skipped} vehicles")

    if len(results) < 5:
        print(f"  WARNING: only {len(results)} vehicles, skipping")
        return None

    vehicles = [r["vehicle_id"] for r in results]
    wide_dq = np.array([r["wide_dq_median"] for r in results])
    narrow_dq = np.array([r["narrow_dq_median"] for r in results])
    n_sessions_list = [r["n_sessions"] for r in results]

    # ── Spearman (rank preservation) ──
    rho, p_val = stats.spearmanr(wide_dq, narrow_dq)
    print(f"\n  Spearman rho = {rho:.4f}, p = {p_val:.6f}")

    # ── Pearson on log (proportional relationship) ──
    log_wide = np.log(wide_dq)
    log_narrow = np.log(narrow_dq)
    pearson_r, pearson_p = stats.pearsonr(log_wide, log_narrow)
    print(f"  Pearson r (log) = {pearson_r:.4f}, p = {pearson_p:.6f}")

    # ── Pairwise ratio agreement ──
    n = len(wide_dq)
    ratio_diffs = []
    for i in range(n):
        for j in range(i+1, n):
            if wide_dq[j] > 0 and narrow_dq[j] > 0:
                wide_ratio = wide_dq[i] / wide_dq[j]
                narrow_ratio = narrow_dq[i] / narrow_dq[j]
                ratio_diffs.append(wide_ratio / narrow_ratio)

    ratio_arr = np.array(ratio_diffs)
    median_ratio = float(np.median(ratio_arr))
    cv_ratio = float(np.std(ratio_arr) / np.mean(ratio_arr)) if np.mean(ratio_arr) > 0 else 99
    iqr_ratio = float(np.percentile(ratio_arr, 75) - np.percentile(ratio_arr, 25))
    n_pairs = len(ratio_arr)

    print(f"  Ratio agreement: median={median_ratio:.3f}, CV={cv_ratio:.3f}, "
          f"IQR={iqr_ratio:.3f}, n_pairs={n_pairs}")

    # ── Descriptive stats ──
    wide_cv = float(np.std(wide_dq) / np.mean(wide_dq))
    narrow_cv = float(np.std(narrow_dq) / np.mean(narrow_dq))
    print(f"  Wide dQ:   mean={np.mean(wide_dq):.1f}, SD={np.std(wide_dq):.1f}, CV={wide_cv:.3f}")
    print(f"  Narrow dQ: mean={np.mean(narrow_dq):.1f}, SD={np.std(narrow_dq):.1f}, CV={narrow_cv:.3f}")

    # ── Conclusion ──
    if rho >= 0.70 and p_val < 0.01:
        conclusion = "PASS"
    elif rho >= 0.50 and p_val < 0.05:
        conclusion = "MARGINAL"
    else:
        conclusion = "FAIL"
    print(f"  → Conclusion: {conclusion}")

    return {
        "n_vehicles": len(vehicles),
        "vehicles": vehicles,
        "wide_window": f"{cfg['wide_lo']}-{cfg['wide_hi']}",
        "narrow_window": f"{cfg['narrow_lo']}-{cfg['narrow_hi']}",
        "wide_dq_median": [round(x, 2) for x in wide_dq.tolist()],
        "narrow_dq_median": [round(x, 2) for x in narrow_dq.tolist()],
        "n_sessions": n_sessions_list,
        "wide_dq_stats": {
            "mean": round(float(np.mean(wide_dq)), 2),
            "std": round(float(np.std(wide_dq)), 2),
            "cv": round(wide_cv, 4),
        },
        "narrow_dq_stats": {
            "mean": round(float(np.mean(narrow_dq)), 2),
            "std": round(float(np.std(narrow_dq)), 2),
            "cv": round(narrow_cv, 4),
        },
        "spearman_rho": round(rho, 4),
        "spearman_p": round(p_val, 6),
        "pearson_r_log": round(pearson_r, 4),
        "pearson_p_log": round(pearson_p, 6),
        "ratio_agreement": {
            "median_ratio": round(median_ratio, 4),
            "cv": round(cv_ratio, 4),
            "iqr": round(iqr_ratio, 4),
            "n_pairs": n_pairs,
        },
        "conclusion": conclusion,
    }


def main():
    print("v12 Ground Truth Validation (v2)")
    print("=" * 60)
    print("Comparing COMMON wide window (0.25V/cell) vs standard narrow window (0.10V/cell)")
    print("Both windows are FIXED → no session-extent confound")
    print()
    t_start = time.time()

    conn = get_conn()
    vehicles = load_vehicles()

    all_results = {}
    for subgroup, cfg in SUBGROUP_CONFIG.items():
        cids = vehicles.get(subgroup, [])
        if not cids:
            print(f"\nSkipping {subgroup}: no vehicles")
            continue
        result = analyze_subgroup(conn, subgroup, cids, cfg)
        if result is not None:
            all_results[subgroup] = result

    conn.close()

    elapsed = time.time() - t_start

    # Summary
    print(f"\n{'='*60}")
    print(f"SUMMARY (elapsed: {elapsed/60:.1f} min)")
    print(f"{'='*60}")
    print(f"{'Subgroup':<20} {'N':>4} {'ρ':>8} {'r(log)':>8} {'Ratio CV':>10} {'Result':>8}")
    print("-" * 62)
    for sg, r in all_results.items():
        print(f"{sg:<20} {r['n_vehicles']:4d} {r['spearman_rho']:8.4f} "
              f"{r['pearson_r_log']:8.4f} {r['ratio_agreement']['cv']:10.4f} "
              f"{r['conclusion']:>8}")

    # Save
    output = {
        "metadata": {
            "description": "Ground truth: common wide window (0.25V/cell) vs standard narrow window (0.10V/cell)",
            "methodology": "Both windows are FIXED voltage ranges. Wide window is 2.5x wider (closer to full-range). "
                           "If rankings agree, narrow-window method captures actual capacity differences.",
            "max_vehicles_per_subgroup": MAX_VEHICLES_PER_SUBGROUP,
            "min_qualifying_sessions": MIN_QUALIFYING_SESSIONS,
            "elapsed_minutes": round(elapsed / 60, 1),
        },
        "results": all_results,
    }

    out_path = "data/v12_ground_truth_results.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
