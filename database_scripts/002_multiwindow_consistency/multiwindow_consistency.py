#!/usr/bin/env python3
"""
Multi-window dQ consistency test (G3).

핵심 질문: 차량 A, B의 dQ 비율이 전압 구간에 무관하게 일정한가?
→ 일정하면 dQ가 실제 용량 차이를 반영하는 신뢰할 수 있는 지표임을 증명.

방법:
1. 3-4개 비중첩 전압 윈도우에서 각각 dQ 측정
2. 차량 쌍별 dQ 비율 계산 (A/B)
3. 비율의 윈도우 간 CV 계산
4. CV < 5% → 부분 측정이 전체 용량 비율을 대표

이 검증이 통과하면:
- "동일 전압 구간의 dQ 차이 = 전체 용량 차이"를 주장 가능
- dQ가 물리적으로 신뢰할 수 있는 건강 지표임을 증명
"""

import psycopg2
import numpy as np
from itertools import combinations
import json
import time as time_mod
from scipy import stats as sp_stats

DB_CONF = {
    'host': 'DB_HOST', 'port': DB_PORT,
    'dbname': 'evcheck_test', 'user': 'DB_USER',
}

# 비중첩 전압 윈도우 (cell voltage 기준)
# NMC 3.45-3.95V 범위를 4개로 분할
MULTI_WINDOWS = [
    (3.50, 3.60, 'W1'),  # 하위 SOC (~25-40%)
    (3.60, 3.70, 'W2'),  # 중하위 SOC (~40-55%)
    (3.70, 3.80, 'W3'),  # 중상위 SOC (~55-68%)
    (3.80, 3.90, 'W4'),  # 상위 SOC (~68-80%)
]

# 조건
MIN_CURRENT = 3.0
MAX_CURRENT = 50.0
MAX_CURRENT_CV = 0.25
EDGE_TRIM_S = 180
TEMP_RANGE = (10, 35)
MIN_SESSIONS = 2


def find_clean_cc_sessions(times, currents, voltages, sacs, temps, gap_s=300):
    """충전 데이터에서 CC 구간 추출 (v2와 동일)."""
    n = len(times)
    if n < 30:
        return []

    session_breaks = [0]
    for i in range(1, n):
        dt = (times[i] - times[i-1]).total_seconds()
        if dt > gap_s:
            session_breaks.append(i)
    session_breaks.append(n)

    sessions = []
    for s in range(len(session_breaks) - 1):
        start = session_breaks[s]
        end = session_breaks[s + 1]
        if end - start < 30:
            continue

        seg_t = times[start:end]
        seg_i = currents[start:end]
        seg_v = voltages[start:end]
        seg_sac = sacs[start:end]
        seg_temp = temps[start:end]

        duration = (seg_t[-1] - seg_t[0]).total_seconds()
        if duration < EDGE_TRIM_S * 2.5:
            continue

        # Edge trim
        trim_s, trim_e = None, None
        t0 = seg_t[0]
        for i in range(len(seg_t)):
            if (seg_t[i] - t0).total_seconds() >= EDGE_TRIM_S and trim_s is None:
                trim_s = i
            if (seg_t[-1] - seg_t[i]).total_seconds() <= EDGE_TRIM_S:
                trim_e = i
                break
        if trim_s is None or trim_e is None or trim_e <= trim_s + 10:
            continue

        tr_i = seg_i[trim_s:trim_e]
        tr_v = seg_v[trim_s:trim_e]
        tr_sac = seg_sac[trim_s:trim_e]
        tr_temp = seg_temp[trim_s:trim_e]
        tr_t = seg_t[trim_s:trim_e]

        i_mean = np.mean(tr_i)
        if i_mean < MIN_CURRENT or i_mean > MAX_CURRENT:
            continue
        if np.std(tr_i) / i_mean > MAX_CURRENT_CV:
            continue

        valid_temp = tr_temp[~np.isnan(tr_temp)]
        if len(valid_temp) > 0:
            tmean = np.mean(valid_temp)
            if tmean < TEMP_RANGE[0] or tmean > TEMP_RANGE[1]:
                continue

        v_diffs = np.diff(tr_v)
        if np.sum(v_diffs >= -0.05) / len(v_diffs) < 0.75:
            continue

        if tr_sac[-1] - tr_sac[0] < 0.5:
            continue

        sessions.append({
            'voltages': tr_v,
            'sacs': tr_sac,
            'current_mean': float(i_mean),
        })

    return sessions


def measure_dq_in_window(session, v_start, v_end):
    """전압 윈도우 내 dQ 측정."""
    v = session['voltages']
    sac = session['sacs']

    if np.min(v) > v_start or np.max(v) < v_end:
        return None

    # 시작점
    above = np.where(v >= v_start)[0]
    if len(above) == 0:
        return None
    si = above[0]

    # 끝점
    below = np.where((v <= v_end) & (np.arange(len(v)) >= si))[0]
    if len(below) == 0:
        return None
    ei = below[-1]

    if ei <= si + 3:
        return None

    dq = sac[ei] - sac[si]
    if dq <= 0:
        return None

    return float(dq)


def main():
    conn = psycopg2.connect(**DB_CONF)
    cur = conn.cursor()

    print("=" * 70)
    print(" Multi-Window dQ Consistency Test (G3)")
    print(" = 차량 간 dQ 비율이 전압 구간에 무관하게 일정한가?")
    print("=" * 70)

    # 서브그룹
    groups = {
        'EV6': ("model_name LIKE 'EV6%'", 192),
        'MEB': ("(model_name LIKE '%Q4%' OR model_name LIKE '%ID.4%' OR model_name LIKE '%ID.5%')", 96),
        'IONIQ5': ("model_name LIKE 'IONIQ5%' AND cell_count = 180", 180),
        'Commercial': ("(model_name LIKE 'PORTER%' OR model_name LIKE 'BONGO%')", 90),
        'Niro_Kona': ("(model_name LIKE 'NIRO%' OR model_name LIKE 'KONA%') AND cell_count = 98", 98),
    }

    all_results = {}

    for gname, (where, cell_count) in groups.items():
        cur.execute(f"""
            SELECT vehicle_id, model_name, cell_count
            FROM vehicle_info WHERE {where} ORDER BY vehicle_id
        """)
        vehicles = cur.fetchall()

        print(f"\n{'─'*70}")
        print(f" {gname} ({len(vehicles)} vehicles, {cell_count}S)")
        print(f"{'─'*70}")

        # 윈도우별 팩 전압 계산
        pack_windows = [(vs * cell_count, ve * cell_count, name)
                        for vs, ve, name in MULTI_WINDOWS]

        print(f"  Windows (pack V):")
        for vs, ve, name in pack_windows:
            print(f"    {name}: {vs:.1f} - {ve:.1f} V")

        # 각 차량의 윈도우별 dQ
        vehicle_dqs = {}  # cid → {W1: median_dq, W2: ..., ...}
        t0 = time_mod.time()

        for vidx, (cid, model, cc) in enumerate(vehicles):
            cur2 = conn.cursor()
            cur2.execute("""
                SELECT timestamp, current, pack_v, sac, temper_mean
                FROM add_records
                WHERE vehicle_id = %s AND chg_state = 1
                ORDER BY timestamp
            """, (cid,))
            rows = cur2.fetchall()
            cur2.close()

            if len(rows) < 30:
                continue

            times = [r[0] for r in rows]
            currents = np.array([float(r[1] or 0) for r in rows])
            voltages = np.array([float(r[2] or 0) for r in rows])
            sacs = np.array([float(r[3] or 0) for r in rows])
            temps = np.array([float(r[4] if r[4] is not None else np.nan) for r in rows])

            sessions = find_clean_cc_sessions(times, currents, voltages, sacs, temps)
            if not sessions:
                continue

            # 각 윈도우별 dQ 측정
            window_dqs = {}
            for vs, ve, wname in pack_windows:
                dqs = []
                for sess in sessions:
                    dq = measure_dq_in_window(sess, vs, ve)
                    if dq is not None:
                        dqs.append(dq)
                if len(dqs) >= MIN_SESSIONS:
                    window_dqs[wname] = {
                        'median': float(np.median(dqs)),
                        'mean': float(np.mean(dqs)),
                        'n': len(dqs),
                        'cv': float(np.std(dqs) / np.mean(dqs)) if np.mean(dqs) > 0 else 0,
                    }

            # 최소 3개 윈도우에서 데이터가 있는 차량만
            if len(window_dqs) >= 3:
                vehicle_dqs[cid] = window_dqs

            if (vidx + 1) % 50 == 0:
                elapsed = time_mod.time() - t0
                print(f"    [{vidx+1}/{len(vehicles)}] {len(vehicle_dqs)} valid, {elapsed:.0f}s")

        elapsed = time_mod.time() - t0
        n_valid = len(vehicle_dqs)
        print(f"  Vehicles with ≥3 windows: {n_valid} ({elapsed:.0f}s)")

        if n_valid < 5:
            print(f"  → Too few, skip")
            continue

        # === 분석 1: 차량별 윈도우 간 dQ 프로필 ===
        print(f"\n  [Window-level dQ summary]")
        for wname in ['W1', 'W2', 'W3', 'W4']:
            vals = [v[wname]['median'] for v in vehicle_dqs.values() if wname in v]
            if vals:
                print(f"    {wname}: N={len(vals)}, "
                      f"mean={np.mean(vals):.2f}Ah, CV={np.std(vals)/np.mean(vals)*100:.1f}%")

        # === 분석 2: 차량 쌍별 dQ 비율 CV ===
        # 공통 윈도우가 있는 차량 쌍에 대해
        cids = list(vehicle_dqs.keys())

        # 모든 쌍은 너무 많으니 랜덤 1000쌍 샘플링
        if len(cids) > 50:
            n_pairs = min(2000, len(cids) * (len(cids)-1) // 2)
            rng = np.random.RandomState(42)
            pair_indices = set()
            while len(pair_indices) < n_pairs:
                i, j = rng.choice(len(cids), 2, replace=False)
                pair_indices.add((min(i,j), max(i,j)))
            pairs = [(cids[i], cids[j]) for i, j in pair_indices]
        else:
            pairs = list(combinations(cids, 2))

        ratio_cvs = []
        ratio_details = []

        for cid_a, cid_b in pairs:
            dqs_a = vehicle_dqs[cid_a]
            dqs_b = vehicle_dqs[cid_b]

            # 공통 윈도우
            common_windows = [w for w in ['W1', 'W2', 'W3', 'W4']
                            if w in dqs_a and w in dqs_b]

            if len(common_windows) < 3:
                continue

            # 비율 계산
            ratios = []
            for w in common_windows:
                r = dqs_a[w]['median'] / dqs_b[w]['median']
                ratios.append(r)

            ratio_cv = np.std(ratios) / np.mean(ratios) * 100
            ratio_cvs.append(ratio_cv)

            ratio_details.append({
                'pair': (cid_a, cid_b),
                'common_windows': len(common_windows),
                'ratios': ratios,
                'ratio_mean': float(np.mean(ratios)),
                'ratio_cv': float(ratio_cv),
            })

        if not ratio_cvs:
            print(f"  → No valid pairs")
            continue

        ratio_cvs = np.array(ratio_cvs)

        print(f"\n  [Pairwise dQ Ratio Consistency]")
        print(f"    Total pairs tested: {len(ratio_cvs)}")
        print(f"    Ratio CV distribution:")
        print(f"      Median: {np.median(ratio_cvs):.1f}%")
        print(f"      Mean:   {np.mean(ratio_cvs):.1f}%")
        print(f"      P25:    {np.percentile(ratio_cvs, 25):.1f}%")
        print(f"      P75:    {np.percentile(ratio_cvs, 75):.1f}%")
        print(f"      P90:    {np.percentile(ratio_cvs, 90):.1f}%")

        pct_below_5 = np.mean(ratio_cvs < 5) * 100
        pct_below_10 = np.mean(ratio_cvs < 10) * 100

        print(f"\n    ★ CV < 5% (excellent): {pct_below_5:.0f}% of pairs")
        print(f"    ★ CV < 10% (good):     {pct_below_10:.0f}% of pairs")

        verdict = "PASS ✓" if pct_below_5 > 50 else "MARGINAL" if pct_below_10 > 50 else "FAIL"
        print(f"    ★★ Verdict: {verdict}")

        if verdict == "PASS ✓":
            print(f"    → dQ 비율이 전압 구간에 무관하게 일정")
            print(f"    → 부분 전압 구간의 dQ 차이 = 전체 용량 차이를 대표")
        elif verdict == "MARGINAL":
            print(f"    → 대부분의 쌍에서 비율 일관성 양호하나 일부 편차 존재")

        # 가장 일관된 쌍 vs 가장 불일관된 쌍 예시
        sorted_pairs = sorted(ratio_details, key=lambda x: x['ratio_cv'])

        print(f"\n    Best pair (lowest ratio CV):")
        best = sorted_pairs[0]
        print(f"      {best['pair'][0]} vs {best['pair'][1]}")
        print(f"      Ratios: {', '.join([f'{r:.3f}' for r in best['ratios']])}")
        print(f"      CV = {best['ratio_cv']:.2f}%")

        print(f"\n    Worst pair (highest ratio CV):")
        worst = sorted_pairs[-1]
        print(f"      {worst['pair'][0]} vs {worst['pair'][1]}")
        print(f"      Ratios: {', '.join([f'{r:.3f}' for r in worst['ratios']])}")
        print(f"      CV = {worst['ratio_cv']:.2f}%")

        # P50 근처 쌍
        mid = sorted_pairs[len(sorted_pairs)//2]
        print(f"\n    Median pair:")
        print(f"      {mid['pair'][0]} vs {mid['pair'][1]}")
        print(f"      Ratios: {', '.join([f'{r:.3f}' for r in mid['ratios']])}")
        print(f"      CV = {mid['ratio_cv']:.2f}%")

        all_results[gname] = {
            'n_vehicles': n_valid,
            'n_pairs': len(ratio_cvs),
            'ratio_cv_median': float(np.median(ratio_cvs)),
            'ratio_cv_p25': float(np.percentile(ratio_cvs, 25)),
            'ratio_cv_p75': float(np.percentile(ratio_cvs, 75)),
            'pct_below_5': float(pct_below_5),
            'pct_below_10': float(pct_below_10),
            'verdict': verdict,
        }

    cur.close()
    conn.close()

    # 최종 요약
    print("\n" + "=" * 70)
    print(" FINAL SUMMARY — Multi-Window Consistency")
    print("=" * 70)

    print(f"\n{'Group':<12} {'N_veh':>6} {'N_pair':>7} {'CV_med':>7} "
          f"{'<5%':>6} {'<10%':>6} {'Verdict':<10}")
    print("─" * 60)

    for gname, r in all_results.items():
        print(f"{gname:<12} {r['n_vehicles']:>6} {r['n_pairs']:>7} "
              f"{r['ratio_cv_median']:>6.1f}% {r['pct_below_5']:>5.0f}% "
              f"{r['pct_below_10']:>5.0f}% {r['verdict']:<10}")

    print(f"""
─────────────────────────────────────────────────────────────────
INTERPRETATION:
━━━━━━━━━━━━━━
• CV < 5%: 차량 쌍의 dQ 비율이 전압 구간별로 5% 이내 일정
  → 어떤 전압 구간에서 측정해도 동일한 용량 비율을 얻음
  → 부분 측정이 전체 용량 차이를 정확히 대표

• 이 검증 + 앞의 dQ vs SOH 비교를 합치면:
  1. dQ는 신뢰할 수 있는 용량 지표 (multi-window 일관성)
  2. 차량 간 dQ 차이가 통계적으로 유의 (quartile test)
  3. BMS SOH는 이 차이를 반영 못함 (ρ≈0, SOH gap ns)

  → "BMS SOH는 실제 배터리 건강을 반영하지 못한다" (물리적으로 반박 불가)
""")

    with open('data/v10_multiwindow_consistency.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    print("Results saved to data/v10_multiwindow_consistency.json")


if __name__ == '__main__':
    main()
