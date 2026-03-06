#!/usr/bin/env python3
"""
v10 Health Indicators Extraction — All Manufacturers
=====================================================
Extract ALL health indicators for every vehicle in v10_profiles.csv:
  1. Slow-charge dQ (common voltage window per subgroup)
  2. DCIR (current step transient, standard conditions)
  3. kWh/%SOC (driving trip energy efficiency)
  4. Thermal impedance proxy (fast charging ΔT/∫I²dt)
  5. Cell voltage std (inter-cell variation)

Per-vehicle streaming cursor, resumable via progress file.

Output: data/v10_health.csv

Usage:
  cd ~/papers/battery_epidemiology
  nohup python3 scripts/v10_health_indicators.py 2>&1 | tee logs/v10_health.log &
"""
import csv
import json
import sys
import os
import time
import argparse
import numpy as np
import psycopg2
from collections import defaultdict
from scipy.interpolate import interp1d

DB = dict(host='DB_HOST', port=DB_PORT, dbname='evcheck_test',
          user='DB_USER', password='DB_PASSWORD')

# ============================================================
# Progress tracking (resumable)
# ============================================================
PROGRESS_FILE = 'data/v10_health_progress.json'

def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {'completed': [], 'results': {}}

def save_progress(progress):
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(progress, f)


# ============================================================
# 1. DCIR extraction
# ============================================================
def calc_dcir(conn, vehicle_id):
    """DCIR from current step transient (dt<10s, dI>=30A)."""
    dcir_standard = []  # SOC 40-60%, temp 15-25°C
    dcir_all_count = 0

    cur = conn.cursor(name=f'dcir_{vehicle_id}')
    cur.itersize = 50000
    cur.execute("""
        SELECT timestamp, soc, pack_v, current, temper_mean
        FROM add_records
        WHERE vehicle_id = %s
        ORDER BY timestamp
    """, (vehicle_id,))

    prev = None
    for row in cur:
        ts, soc, pack_v, current_val, temp = row
        if any(v is None for v in (soc, pack_v, current_val, temp)):
            prev = None
            continue

        if prev is not None:
            dt = (ts - prev[0]).total_seconds()
            di = current_val - prev[3]
            if 0 < dt < 10 and abs(di) >= 30:
                dv = pack_v - prev[2]
                dcir = abs(dv / di) * 1000  # mOhm
                if 20 <= dcir <= 1000:
                    dcir_all_count += 1
                    avg_soc = (soc + prev[1]) / 2
                    avg_temp = (temp + prev[4]) / 2
                    if 40 <= avg_soc <= 60 and 15 <= avg_temp <= 25:
                        dcir_standard.append(dcir)

        prev = (ts, soc, pack_v, current_val, temp)
    cur.close()

    result = {
        'dcir_standard_median': None,
        'dcir_standard_std': None,
        'n_dcir_standard': len(dcir_standard),
        'n_dcir_all': dcir_all_count,
    }
    if dcir_standard:
        vals = sorted(dcir_standard)
        n = len(vals)
        result['dcir_standard_median'] = round(vals[n//2], 2)
        mean_v = sum(vals) / n
        result['dcir_standard_std'] = round((sum((x - mean_v)**2 for x in vals) / n) ** 0.5, 2)

    return result


# ============================================================
# 2. Cell voltage std
# ============================================================
def calc_cell_stats(conn, vehicle_id, n_cells):
    """Cell voltage std and max deviation from 2000-record sample."""
    if not n_cells or n_cells < 2:
        return {'cell_v_std': None, 'cell_v_max_dev': None}

    cur = conn.cursor()
    cur.execute("""
        SELECT cells FROM add_records
        WHERE vehicle_id = %s AND cells IS NOT NULL AND array_length(cells,1) = %s
        ORDER BY timestamp
        LIMIT 2000
    """, (vehicle_id, n_cells))

    cell_sums = [0.0] * n_cells
    cell_counts = [0] * n_cells
    n_rows = 0

    for (cells,) in cur:
        if cells and len(cells) == n_cells:
            for i, v in enumerate(cells):
                if v and v > 0:
                    cell_sums[i] += v
                    cell_counts[i] += 1
            n_rows += 1
    cur.close()

    if n_rows < 100:
        return {'cell_v_std': None, 'cell_v_max_dev': None}

    cell_means = [s / c if c > 0 else 0 for s, c in zip(cell_sums, cell_counts)]
    cell_means = [m for m in cell_means if m > 0]

    if len(cell_means) < 2:
        return {'cell_v_std': None, 'cell_v_max_dev': None}

    overall = sum(cell_means) / len(cell_means)
    var = sum((m - overall)**2 for m in cell_means) / len(cell_means)
    std = var ** 0.5
    max_dev = max(abs(m - overall) for m in cell_means)

    return {
        'cell_v_std': round(std * 1000, 3),  # mV
        'cell_v_max_dev': round(max_dev * 1000, 3)  # mV
    }


# ============================================================
# 3. kWh/%SOC (energy efficiency)
# ============================================================
TRIP_GAP = 300
MIN_DISTANCE = 2.0
MIN_ENERGY = 0.2
MIN_SOC_CHANGE = 1.0
MIN_TRIP_POINTS = 20

def calc_kwh_per_soc(conn, vehicle_id):
    """Extract kWh/%SOC from driving trips."""
    cur = conn.cursor(name=f'eff_{vehicle_id}')
    cur.itersize = 50000
    cur.execute("""
        SELECT timestamp, mileage, kwh, speed, temper_mean, soc
        FROM add_records
        WHERE vehicle_id = %s AND speed > 3
          AND mileage IS NOT NULL AND kwh IS NOT NULL
        ORDER BY timestamp
    """, (vehicle_id,))

    trips = []
    current_trip = []
    prev_ts = None

    for row in cur:
        ts, mileage, kwh, speed, temp, soc = row
        if mileage is None or kwh is None or mileage <= 0:
            continue
        if prev_ts and (ts - prev_ts).total_seconds() > TRIP_GAP:
            if current_trip:
                trips.append(current_trip)
            current_trip = []
        current_trip.append((ts, float(mileage), float(kwh), float(speed) if speed else 0,
                             float(temp) if temp else None, float(soc) if soc else None))
        prev_ts = ts

    if current_trip:
        trips.append(current_trip)
    cur.close()

    kwh_per_soc_vals = []
    for trip in trips:
        if len(trip) < MIN_TRIP_POINTS:
            continue
        duration = (trip[-1][0] - trip[0][0]).total_seconds()
        if duration < 60:
            continue

        mileages = [p[1] for p in trip if p[1] > 0]
        if len(mileages) < 2:
            continue
        distance = mileages[-1] - mileages[0]
        if distance < MIN_DISTANCE or distance > 500:
            continue

        energy = trip[0][2] - trip[-1][2]  # kwh remaining decreases
        if energy < MIN_ENERGY:
            continue

        socs = [p[5] for p in trip if p[5] is not None]
        if len(socs) < 2:
            continue
        soc_change = socs[0] - socs[-1]
        if soc_change < MIN_SOC_CHANGE:
            continue

        kwh_per_soc = energy / soc_change
        km_per_kwh = distance / energy
        if km_per_kwh < 1.0 or km_per_kwh > 15.0:
            continue

        kwh_per_soc_vals.append(kwh_per_soc)

    result = {
        'kwh_per_soc_median': None,
        'kwh_per_soc_std': None,
        'n_efficiency_trips': len(kwh_per_soc_vals),
    }
    if kwh_per_soc_vals:
        arr = np.array(kwh_per_soc_vals)
        result['kwh_per_soc_median'] = round(float(np.median(arr)), 4)
        result['kwh_per_soc_std'] = round(float(np.std(arr)), 4) if len(arr) > 1 else 0
    return result


# ============================================================
# 4. Thermal impedance
# ============================================================
def calc_thermal_impedance(conn, vehicle_id, n_cells):
    """Thermal impedance proxy from fast charging sessions."""
    SESSION_GAP = 120
    MIN_CURRENT = 80.0
    MIN_DURATION = 180
    MIN_DELTA_T = 2.0
    MIN_POINTS = 20

    cur = conn.cursor(name=f'therm_{vehicle_id}')
    cur.itersize = 50000
    cur.execute("""
        SELECT timestamp, current, temper_mean, soc
        FROM add_records
        WHERE vehicle_id = %s AND state = 1 AND current > 60
        ORDER BY timestamp
    """, (vehicle_id,))

    sessions = []
    current_session = []
    prev_ts = None

    for row in cur:
        ts, curr, temp, soc = row
        if temp is None or curr is None:
            continue
        if prev_ts and (ts - prev_ts).total_seconds() > SESSION_GAP:
            if current_session:
                sessions.append(current_session)
            current_session = []
        current_session.append((ts, float(curr), float(temp), float(soc) if soc else None))
        prev_ts = ts

    if current_session:
        sessions.append(current_session)
    cur.close()

    thermal_vals = []
    for sess in sessions:
        if len(sess) < MIN_POINTS:
            continue
        duration = (sess[-1][0] - sess[0][0]).total_seconds()
        if duration < MIN_DURATION:
            continue

        currents = [s[1] for s in sess]
        if np.mean(currents) < MIN_CURRENT:
            continue

        temps = [s[2] for s in sess]
        n_avg = min(5, len(sess) // 4)
        t_start = np.mean(temps[:n_avg])
        t_peak = max(temps)
        delta_t = t_peak - t_start
        if delta_t < MIN_DELTA_T:
            continue

        heat_input = 0.0
        for i in range(1, len(sess)):
            dt = (sess[i][0] - sess[i-1][0]).total_seconds()
            if dt > 30:
                continue
            i_avg = (sess[i][1] + sess[i-1][1]) / 2.0
            heat_input += i_avg ** 2 * dt

        heat_per_cell = heat_input / n_cells if n_cells > 0 else heat_input
        if heat_per_cell <= 0:
            continue

        thermal_imp = delta_t / (heat_per_cell / 1e6)
        thermal_vals.append(thermal_imp)

    result = {
        'thermal_imp_median': None,
        'thermal_imp_std': None,
        'n_thermal_sessions': len(thermal_vals),
    }
    if thermal_vals:
        arr = np.array(thermal_vals)
        result['thermal_imp_median'] = round(float(np.median(arr)), 4)
        result['thermal_imp_std'] = round(float(np.std(arr)), 4) if len(arr) > 1 else 0
    return result


# ============================================================
# 5. Slow-charge dQ extraction
# ============================================================
SESSION_GAP = 300
SLOW_CURRENT_MAX = 40
SLOW_CURRENT_MIN = 5
CC_CURRENT_TOL = 0.15
CC_MIN_DURATION = 300
CC_MIN_POINTS = 15
TRIM_START = 30

def extract_slow_charge_profiles(conn, vehicle_id, n_cells):
    """Extract slow-charge V-Q profiles for one vehicle."""
    cur = conn.cursor(name=f'slow_{vehicle_id}')
    cur.itersize = 100000
    cur.execute("""
        SELECT timestamp, current, pack_v, soc, temper_mean
        FROM add_records
        WHERE vehicle_id = %s AND state = 1
          AND current > %s AND current < %s
        ORDER BY timestamp
    """, (vehicle_id, SLOW_CURRENT_MIN, SLOW_CURRENT_MAX))
    rows = cur.fetchall()
    cur.close()

    if len(rows) < 20:
        return []

    # Split into sessions
    sessions = []
    sess_start = 0
    for i in range(1, len(rows)):
        gap = (rows[i][0] - rows[i-1][0]).total_seconds()
        if gap > SESSION_GAP or i == len(rows) - 1:
            end_idx = i if gap > SESSION_GAP else i + 1
            sess = rows[sess_start:end_idx]
            sess_start = i
            if len(sess) >= CC_MIN_POINTS:
                sessions.append(sess)

    profiles = []
    for sess in sessions:
        times = [r[0] for r in sess]
        currents = np.array([float(r[1]) if r[1] else 0 for r in sess])
        voltages = np.array([float(r[2]) / n_cells if r[2] else 0 for r in sess])

        i_mean = np.mean(currents)
        if i_mean < SLOW_CURRENT_MIN:
            continue
        if np.std(currents) / i_mean > CC_CURRENT_TOL:
            continue

        duration = (times[-1] - times[0]).total_seconds()
        if duration < CC_MIN_DURATION:
            continue

        t0 = times[0]
        trimmed_idx = [k for k in range(len(times))
                      if (times[k] - t0).total_seconds() >= TRIM_START]
        if len(trimmed_idx) < CC_MIN_POINTS:
            continue

        seg_v = voltages[trimmed_idx]
        seg_i = currents[trimmed_idx]
        seg_times = [times[k] for k in trimmed_idx]

        if seg_v[-1] <= seg_v[0]:
            continue

        # Cumulative Q
        q_cum = [0.0]
        for k in range(len(trimmed_idx) - 1):
            dt = (seg_times[k+1] - seg_times[k]).total_seconds()
            avg_i = (seg_i[k] + seg_i[k+1]) / 2
            q_cum.append(q_cum[-1] + avg_i * dt / 3600)
        q_cum = np.array(q_cum)

        # Strictly increasing voltage
        clean_v, clean_q = [seg_v[0]], [q_cum[0]]
        for k in range(1, len(seg_v)):
            if seg_v[k] > clean_v[-1] + 0.0001:
                clean_v.append(seg_v[k])
                clean_q.append(q_cum[k])

        if len(clean_v) < 5:
            continue

        profiles.append({
            'v': np.array(clean_v),
            'q': np.array(clean_q),
            'avg_i': float(np.mean(seg_i)),
        })

    return profiles


def compute_dq_for_subgroup(all_profiles, subgroup_cids, window_width=0.06):
    """Compute dQ in common voltage window for a subgroup.
    Returns dict: {vehicle_id: {'dq_median': ..., 'dq_cv': ..., 'n_profiles': ...}}
    """
    cids_with_data = [c for c in subgroup_cids if c in all_profiles and len(all_profiles[c]) >= 1]
    if len(cids_with_data) < 3:
        return {}, None, None

    # Find common voltage range (80th percentile overlap)
    veh_v_ranges = {}
    for cid in cids_with_data:
        vmins = [p['v'].min() for p in all_profiles[cid]]
        vmaxs = [p['v'].max() for p in all_profiles[cid]]
        veh_v_ranges[cid] = (min(vmins), max(vmaxs))

    sorted_los = sorted([r[0] for r in veh_v_ranges.values()])
    sorted_his = sorted([r[1] for r in veh_v_ranges.values()], reverse=True)
    n80 = max(1, int(len(cids_with_data) * 0.2))
    common_lo = sorted_los[-1-n80] if len(sorted_los) > n80 else sorted_los[-1]
    common_hi = sorted_his[n80] if len(sorted_his) > n80 else sorted_his[0]

    if common_hi - common_lo < window_width:
        return {}, None, None

    v_mid = (common_lo + common_hi) / 2
    v_lo = round(v_mid - window_width/2, 4)
    v_hi = round(v_mid + window_width/2, 4)

    # Compute median dQ per vehicle
    veh_dq = {}
    for cid in cids_with_data:
        dqs = []
        for p in all_profiles[cid]:
            if p['v'][0] > v_lo or p['v'][-1] < v_hi:
                continue
            try:
                f = interp1d(p['v'], p['q'], kind='linear')
                dq = float(f(v_hi) - f(v_lo))
                if dq > 0.01:
                    dqs.append(dq)
            except:
                pass
        if dqs:
            dq_arr = np.array(dqs)
            veh_dq[cid] = {
                'dq_median': round(float(np.median(dq_arr)), 4),
                'dq_cv': round(float(np.std(dq_arr) / np.median(dq_arr) * 100), 2) if len(dqs) > 1 else 0,
                'n_dq_profiles': len(dqs),
            }

    return veh_dq, v_lo, v_hi


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='v10 health indicators extraction')
    parser.add_argument('--profiles', default='data/v10_profiles.csv',
                        help='Input profiles CSV')
    parser.add_argument('--out', default='data/v10_health.csv',
                        help='Output CSV path')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from progress file')
    args = parser.parse_args()

    # Load vehicle list
    vehicles = []
    with open(args.profiles) as f:
        reader = csv.DictReader(f)
        for row in reader:
            vehicles.append({
                'vehicle_id': row['vehicle_id'],
                'cell_count': int(row['cell_count']),
                'analysis_subgroup': row['analysis_subgroup'],
                'manufacturer_group': row['manufacturer_group'],
            })

    print(f"Loaded {len(vehicles)} vehicles from {args.profiles}", flush=True)

    # Group by subgroup for dQ window computation
    subgroup_map = defaultdict(list)
    for v in vehicles:
        subgroup_map[v['analysis_subgroup']].append(v['vehicle_id'])

    print(f"Subgroups: {dict((k, len(v)) for k, v in subgroup_map.items())}", flush=True)

    # Resume support
    progress = load_progress() if args.resume else {'completed': [], 'results': {}}
    completed_set = set(progress['completed'])
    pending = [v for v in vehicles if v['vehicle_id'] not in completed_set]
    print(f"Pending: {len(pending)} (completed: {len(completed_set)})", flush=True)

    conn = psycopg2.connect(**DB)
    conn.set_session(readonly=True)

    # ===== Phase 1: Extract DCIR, cell stats, kWh/%SOC, thermal per vehicle =====
    print(f"\n{'='*70}", flush=True)
    print("PHASE 1: Per-vehicle indicators (DCIR, cell_v, kWh/%SOC, thermal)")
    print(f"{'='*70}", flush=True)

    all_results = dict(progress.get('results', {}))
    t0 = time.time()

    for i, v in enumerate(pending):
        cid = v['vehicle_id']
        cc = v['cell_count']
        t1 = time.time()

        if (i + 1) % 20 == 0 or i == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed * 60 if elapsed > 0 else 0
            remaining = (len(pending) - i - 1) / rate if rate > 0 else 0
            print(f"\n  [{i+1}/{len(pending)}] {elapsed/60:.1f}min elapsed, "
                  f"~{remaining:.0f}min remaining", flush=True)

        try:
            dcir = calc_dcir(conn, cid)
            cell = calc_cell_stats(conn, cid, cc)
            eff = calc_kwh_per_soc(conn, cid)
            thermal = calc_thermal_impedance(conn, cid, cc)
        except Exception as e:
            print(f"  ERROR {cid}: {e}", flush=True)
            dcir = {'dcir_standard_median': None, 'dcir_standard_std': None,
                    'n_dcir_standard': 0, 'n_dcir_all': 0}
            cell = {'cell_v_std': None, 'cell_v_max_dev': None}
            eff = {'kwh_per_soc_median': None, 'kwh_per_soc_std': None,
                   'n_efficiency_trips': 0}
            thermal = {'thermal_imp_median': None, 'thermal_imp_std': None,
                       'n_thermal_sessions': 0}

        result = {'vehicle_id': cid, 'cell_count': cc}
        result.update(dcir)
        result.update(cell)
        result.update(eff)
        result.update(thermal)
        all_results[cid] = result

        elapsed_v = time.time() - t1
        d_str = f"DCIR={dcir['dcir_standard_median']}" if dcir['dcir_standard_median'] else '-'
        e_str = f"kWh/{eff['n_efficiency_trips']}t" if eff['n_efficiency_trips'] else '-'
        t_str = f"T={thermal['thermal_imp_median']}" if thermal['thermal_imp_median'] else '-'
        print(f"  {cid}: {d_str} {e_str} {t_str} ({elapsed_v:.1f}s)", flush=True)

        # Save progress every 50 vehicles
        if (i + 1) % 50 == 0:
            progress['completed'] = list(set(progress.get('completed', [])) |
                                         {v['vehicle_id'] for v in pending[:i+1]})
            progress['results'] = {k: {kk: vv for kk, vv in v.items()
                                       if not isinstance(vv, np.ndarray)}
                                   for k, v in all_results.items()}
            save_progress(progress)
            print(f"  [Progress saved: {len(progress['completed'])} vehicles]", flush=True)

    phase1_time = time.time() - t0
    print(f"\nPhase 1 complete: {len(all_results)} vehicles in {phase1_time/60:.1f}min", flush=True)

    # ===== Phase 2: Slow-charge dQ (subgroup-level windows) =====
    print(f"\n{'='*70}", flush=True)
    print("PHASE 2: Slow-charge dQ (per subgroup)")
    print(f"{'='*70}", flush=True)

    # Extract V-Q profiles for all vehicles
    t2 = time.time()
    all_profiles = {}
    profile_count = 0

    for i, v in enumerate(vehicles):
        cid = v['vehicle_id']
        cc = v['cell_count']

        if (i + 1) % 50 == 0 or i == 0:
            elapsed = time.time() - t2
            rate = (i + 1) / elapsed * 60 if elapsed > 0 else 0
            print(f"  [{i+1}/{len(vehicles)}] Profiles: {profile_count}, "
                  f"{rate:.1f} veh/min", flush=True)

        try:
            profiles = extract_slow_charge_profiles(conn, cid, cc)
            if profiles:
                all_profiles[cid] = profiles
                profile_count += len(profiles)
        except Exception as e:
            print(f"  ERROR {cid} slow-charge: {e}", flush=True)

    print(f"\n  Total: {len(all_profiles)} vehicles with profiles, "
          f"{profile_count} profiles total", flush=True)

    # Compute dQ per subgroup
    print(f"\n  Computing dQ per subgroup...", flush=True)
    subgroup_dq_info = {}
    for sg, sg_cids in subgroup_map.items():
        if len(sg_cids) < 5:
            continue
        veh_dq, v_lo, v_hi = compute_dq_for_subgroup(all_profiles, sg_cids)
        if veh_dq:
            subgroup_dq_info[sg] = {
                'window': (v_lo, v_hi),
                'n_valid': len(veh_dq),
            }
            # Merge into results
            for cid, dq_data in veh_dq.items():
                if cid in all_results:
                    all_results[cid].update(dq_data)

            print(f"    {sg}: {len(veh_dq)}/{len(sg_cids)} with dQ, "
                  f"window [{v_lo:.4f}-{v_hi:.4f}]", flush=True)
        else:
            print(f"    {sg}: no common window found", flush=True)

    phase2_time = time.time() - t2
    print(f"\nPhase 2 complete: {phase2_time/60:.1f}min", flush=True)

    conn.close()

    # ===== Write output =====
    output_fields = [
        'vehicle_id', 'cell_count',
        'dcir_standard_median', 'dcir_standard_std', 'n_dcir_standard', 'n_dcir_all',
        'cell_v_std', 'cell_v_max_dev',
        'kwh_per_soc_median', 'kwh_per_soc_std', 'n_efficiency_trips',
        'thermal_imp_median', 'thermal_imp_std', 'n_thermal_sessions',
        'dq_median', 'dq_cv', 'n_dq_profiles',
    ]

    rows_out = []
    for v in vehicles:
        cid = v['vehicle_id']
        if cid in all_results:
            row = {}
            for f in output_fields:
                val = all_results[cid].get(f, '')
                row[f] = val if val is not None else ''
            rows_out.append(row)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=output_fields)
        writer.writeheader()
        writer.writerows(rows_out)

    total_time = time.time() - t0
    print(f"\n{'='*70}", flush=True)
    print(f"v10 Health Indicators Complete", flush=True)
    print(f"  Output: {args.out} ({len(rows_out)} vehicles)", flush=True)
    print(f"  Total time: {total_time/60:.1f}min", flush=True)

    # Summary
    n_dcir = sum(1 for r in rows_out if r.get('dcir_standard_median'))
    n_dq = sum(1 for r in rows_out if r.get('dq_median'))
    n_eff = sum(1 for r in rows_out if r.get('kwh_per_soc_median'))
    n_therm = sum(1 for r in rows_out if r.get('thermal_imp_median'))
    n_cell = sum(1 for r in rows_out if r.get('cell_v_std'))
    print(f"  DCIR: {n_dcir}, dQ: {n_dq}, kWh/%SOC: {n_eff}, "
          f"Thermal: {n_therm}, Cell V: {n_cell}", flush=True)

    # Clean up progress file
    if os.path.exists(PROGRESS_FILE):
        os.remove(PROGRESS_FILE)
        print(f"  Progress file removed", flush=True)

    # Save dQ subgroup info
    dq_info_path = 'data/v10_dq_subgroup_info.json'
    with open(dq_info_path, 'w') as f:
        json.dump({k: {'window_lo': v['window'][0], 'window_hi': v['window'][1],
                       'n_valid': v['n_valid']}
                   for k, v in subgroup_dq_info.items()}, f, indent=2)
    print(f"  dQ subgroup info: {dq_info_path}", flush=True)


if __name__ == '__main__':
    main()
