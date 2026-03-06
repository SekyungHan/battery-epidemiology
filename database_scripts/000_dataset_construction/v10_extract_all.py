#!/usr/bin/env python3
"""
v10 Full Fleet Profile Extraction — All Manufacturers
=====================================================
Extract usage profiles for ALL vehicles in vehicle_info,
joining with add_records for SOC/temp/C-rate bins and statistics.

Uses vehicle_info for manufacturer/model/nominal_kwh (no hardcoded mapping).
C-rate computed per-vehicle: nominal_ah = nominal_kwh*1000 / (cell_count * 3.7)

Output: data/v10_profiles.csv (~1,100+ rows)

Usage:
  cd ~/papers/battery_epidemiology
  python3 scripts/v10_extract_all.py [--min-records 1000] [--out data/v10_profiles.csv]
"""
import csv
import sys
import os
import time
import argparse
import psycopg2

DB = dict(host='DB_HOST', port=DB_PORT, dbname='evcheck_test',
          user='DB_USER', password='DB_PASSWORD')

# Manufacturer group mapping (normalize Korean/English variants)
MANUFACTURER_GROUP = {
    '현대': 'HK', '기아': 'HK', '제네시스': 'HK',
    'Hyundai': 'HK', 'Hyundai/Kia': 'HK',
    '아우디': 'AV', '폭스바겐': 'AV',
    'Audi/Volkswagen': 'AV',
    '테슬라': 'Tesla',
    '쌍용': 'Other', 'GM': 'Other',
}

# Analysis subgroup logic (based on cell_count + manufacturer)
def get_analysis_subgroup(manufacturer, model_group, cell_count, spec_id):
    """Assign analysis subgroup for WDF analysis."""
    mfg = MANUFACTURER_GROUP.get(manufacturer, 'Other')

    if mfg == 'HK':
        if cell_count == 192:
            return 'EV6_platform'
        elif cell_count == 180:
            return 'IONIQ5'
        elif cell_count == 98:
            return 'Niro_Kona_98S'
        elif cell_count in (90,):
            return 'Commercial_90S'
        elif cell_count == 93:
            return 'EV3_93S'
        elif cell_count == 96:
            return 'HK_96S'
        elif cell_count == 144:
            return 'HK_144S'
        elif cell_count == 152:
            return 'EV9_152S'
        elif cell_count == 84:
            return 'Casper_84S'
        else:
            return f'HK_Other_{cell_count}S'
    elif mfg == 'AV':
        if cell_count == 96:
            return 'MEB_96S'
        elif cell_count == 180:
            return 'AV_180S'
        else:
            return f'AV_Other_{cell_count}S'
    elif mfg == 'Tesla':
        if cell_count == 96:
            return 'Tesla_96S'
        elif cell_count == 108:
            return 'Tesla_108S'
        else:
            return f'Tesla_{cell_count}S'
    else:
        return f'Other_{cell_count}S'


def main():
    parser = argparse.ArgumentParser(description='v10 full fleet profile extraction')
    parser.add_argument('--min-records', type=int, default=1000,
                        help='Minimum add_records per vehicle (default: 1000)')
    parser.add_argument('--out', default='data/v10_profiles.csv',
                        help='Output CSV path')
    args = parser.parse_args()

    t0 = time.time()
    conn = psycopg2.connect(**DB)
    conn.set_session(readonly=True)

    # Step 1: Load vehicle_info
    print("Loading vehicle_info...", flush=True)
    cur = conn.cursor()
    cur.execute("""
        SELECT vehicle_id, spec_id, manufacturer, model_group, model_name,
               cell_count, nominal_kwh
        FROM vehicle_info
        WHERE cell_count IS NOT NULL AND cell_count > 0
    """)
    vehicles = {}
    for row in cur.fetchall():
        cid, spec_id, mfr, mg, mn, cc, nkwh = row
        vehicles[cid] = {
            'spec_id': spec_id or '',
            'manufacturer': mfr or '',
            'model_group_orig': mg or '',
            'model_name': mn or '',
            'cell_count': cc,
            'nominal_kwh': nkwh if nkwh and nkwh > 0 else None,
        }
    cur.close()
    print(f"  {len(vehicles)} vehicles in vehicle_info", flush=True)

    # Step 2: Extract profiles via SQL GROUP BY with vehicle_info JOIN
    # We use a single large query with subquery for efficiency
    print("\nExtracting profiles (SQL GROUP BY)...", flush=True)

    # Build the extraction query
    # C-rate needs nominal_ah per vehicle, which comes from vehicle_info
    # nominal_ah = nominal_kwh * 1000 / (cell_count * 3.7)
    # We compute this in SQL via JOIN
    sql = """
    WITH vehicle_nominal AS (
        SELECT
            vehicle_id,
            cell_count,
            nominal_kwh,
            CASE
                WHEN nominal_kwh > 0 AND cell_count > 0
                THEN nominal_kwh * 1000.0 / (cell_count * 3.7)
                ELSE 100.0
            END AS nominal_ah
        FROM vehicle_info
        WHERE cell_count IS NOT NULL AND cell_count > 0
    )
    SELECT
        ar.vehicle_id,
        vn.cell_count,
        vn.nominal_kwh,
        vn.nominal_ah,
        count(*) AS n_records,
        round(avg(ar.pack_v)::numeric, 3) AS avg_pack_v,
        min(ar.timestamp) AS first_ts,
        max(ar.timestamp) AS last_ts,
        max(CASE WHEN ar.mileage > 0 AND ar.mileage < 1000000 THEN ar.mileage END) AS max_mileage,
        round((max(CASE WHEN ar.mileage > 0 AND ar.mileage < 1000000 THEN ar.mileage END) -
               min(CASE WHEN ar.mileage > 0 AND ar.mileage < 1000000 THEN ar.mileage END))::numeric) AS obs_km,
        EXTRACT(EPOCH FROM max(ar.timestamp) - min(ar.timestamp)) / (30.44 * 86400) AS data_months,
        round(avg(ar.soc)::numeric, 2) AS avg_soc,
        round(stddev(ar.soc)::numeric, 2) AS soc_std,
        round(avg(ar.speed)::numeric, 2) AS avg_speed,
        round(avg(ar.temper_mean)::numeric, 2) AS avg_temp,
        round((max(ar.sac) - min(ar.sac))::numeric, 1) AS sac_range,
        sum(CASE WHEN ar.state = 1 THEN 1 ELSE 0 END) AS n_charging,
        sum(CASE WHEN ar.state = -1 THEN 1 ELSE 0 END) AS n_discharging,
        -- SOC bins (10 bins)
        round((sum(CASE WHEN ar.soc >= 0 AND ar.soc < 10 THEN 1 ELSE 0 END)::float / NULLIF(count(*),0))::numeric, 6) AS soc_bin_0,
        round((sum(CASE WHEN ar.soc >= 10 AND ar.soc < 20 THEN 1 ELSE 0 END)::float / NULLIF(count(*),0))::numeric, 6) AS soc_bin_1,
        round((sum(CASE WHEN ar.soc >= 20 AND ar.soc < 30 THEN 1 ELSE 0 END)::float / NULLIF(count(*),0))::numeric, 6) AS soc_bin_2,
        round((sum(CASE WHEN ar.soc >= 30 AND ar.soc < 40 THEN 1 ELSE 0 END)::float / NULLIF(count(*),0))::numeric, 6) AS soc_bin_3,
        round((sum(CASE WHEN ar.soc >= 40 AND ar.soc < 50 THEN 1 ELSE 0 END)::float / NULLIF(count(*),0))::numeric, 6) AS soc_bin_4,
        round((sum(CASE WHEN ar.soc >= 50 AND ar.soc < 60 THEN 1 ELSE 0 END)::float / NULLIF(count(*),0))::numeric, 6) AS soc_bin_5,
        round((sum(CASE WHEN ar.soc >= 60 AND ar.soc < 70 THEN 1 ELSE 0 END)::float / NULLIF(count(*),0))::numeric, 6) AS soc_bin_6,
        round((sum(CASE WHEN ar.soc >= 70 AND ar.soc < 80 THEN 1 ELSE 0 END)::float / NULLIF(count(*),0))::numeric, 6) AS soc_bin_7,
        round((sum(CASE WHEN ar.soc >= 80 AND ar.soc < 90 THEN 1 ELSE 0 END)::float / NULLIF(count(*),0))::numeric, 6) AS soc_bin_8,
        round((sum(CASE WHEN ar.soc >= 90 THEN 1 ELSE 0 END)::float / NULLIF(count(*),0))::numeric, 6) AS soc_bin_9,
        -- Temp bins (5 bins)
        round((sum(CASE WHEN ar.temper_mean < 5 THEN 1 ELSE 0 END)::float / NULLIF(count(*),0))::numeric, 6) AS temp_bin_0,
        round((sum(CASE WHEN ar.temper_mean >= 5 AND ar.temper_mean < 15 THEN 1 ELSE 0 END)::float / NULLIF(count(*),0))::numeric, 6) AS temp_bin_1,
        round((sum(CASE WHEN ar.temper_mean >= 15 AND ar.temper_mean < 25 THEN 1 ELSE 0 END)::float / NULLIF(count(*),0))::numeric, 6) AS temp_bin_2,
        round((sum(CASE WHEN ar.temper_mean >= 25 AND ar.temper_mean < 35 THEN 1 ELSE 0 END)::float / NULLIF(count(*),0))::numeric, 6) AS temp_bin_3,
        round((sum(CASE WHEN ar.temper_mean >= 35 THEN 1 ELSE 0 END)::float / NULLIF(count(*),0))::numeric, 6) AS temp_bin_4,
        -- C-rate bins (per-vehicle nominal_ah)
        round((sum(CASE WHEN abs(ar.current) / vn.nominal_ah < 0.1 THEN 1 ELSE 0 END)::float / NULLIF(count(*),0))::numeric, 6) AS crate_bin_0,
        round((sum(CASE WHEN abs(ar.current) / vn.nominal_ah >= 0.1
             AND abs(ar.current) / vn.nominal_ah < 0.3 THEN 1 ELSE 0 END)::float / NULLIF(count(*),0))::numeric, 6) AS crate_bin_1,
        round((sum(CASE WHEN abs(ar.current) / vn.nominal_ah >= 0.3
             AND abs(ar.current) / vn.nominal_ah < 0.5 THEN 1 ELSE 0 END)::float / NULLIF(count(*),0))::numeric, 6) AS crate_bin_2,
        round((sum(CASE WHEN abs(ar.current) / vn.nominal_ah >= 0.5
             AND abs(ar.current) / vn.nominal_ah < 1.0 THEN 1 ELSE 0 END)::float / NULLIF(count(*),0))::numeric, 6) AS crate_bin_3,
        round((sum(CASE WHEN abs(ar.current) / vn.nominal_ah >= 1.0 THEN 1 ELSE 0 END)::float / NULLIF(count(*),0))::numeric, 6) AS crate_bin_4
    FROM add_records ar
    JOIN vehicle_nominal vn ON ar.vehicle_id = vn.vehicle_id
    GROUP BY ar.vehicle_id, vn.cell_count, vn.nominal_kwh, vn.nominal_ah
    HAVING count(*) >= %s
    ORDER BY ar.vehicle_id
    """

    cur = conn.cursor()
    print(f"  Running extraction query (min_records={args.min_records})...", flush=True)
    t_query = time.time()
    cur.execute(sql, (args.min_records,))
    rows = cur.fetchall()
    col_names = [desc[0] for desc in cur.description]
    cur.close()
    conn.close()

    print(f"  Query complete: {len(rows)} vehicles in {time.time()-t_query:.1f}s", flush=True)

    # Step 3: Merge with vehicle_info metadata and write CSV
    output_fields = [
        'vehicle_id', 'manufacturer', 'manufacturer_group', 'model_group_orig',
        'model_name', 'spec_id', 'analysis_subgroup',
        'cell_count', 'nominal_kwh', 'nominal_ah',
        'n_records', 'avg_pack_v', 'first_ts', 'last_ts',
        'max_mileage', 'obs_km', 'data_months',
        'avg_soc', 'soc_std', 'avg_speed', 'avg_temp',
        'sac_range', 'n_charging', 'n_discharging',
        'soc_bin_0', 'soc_bin_1', 'soc_bin_2', 'soc_bin_3', 'soc_bin_4',
        'soc_bin_5', 'soc_bin_6', 'soc_bin_7', 'soc_bin_8', 'soc_bin_9',
        'temp_bin_0', 'temp_bin_1', 'temp_bin_2', 'temp_bin_3', 'temp_bin_4',
        'crate_bin_0', 'crate_bin_1', 'crate_bin_2', 'crate_bin_3', 'crate_bin_4',
    ]

    results = []
    col_idx = {name: i for i, name in enumerate(col_names)}

    for row in rows:
        cid = row[col_idx['vehicle_id']]
        vinfo = vehicles.get(cid, {})
        mfr = vinfo.get('manufacturer', '')
        mfr_group = MANUFACTURER_GROUP.get(mfr, 'Other')
        cc = row[col_idx['cell_count']]
        spec_id = vinfo.get('spec_id', '')

        subgroup = get_analysis_subgroup(
            mfr, vinfo.get('model_group_orig', ''), cc, spec_id)

        result = {
            'vehicle_id': cid,
            'manufacturer': mfr,
            'manufacturer_group': mfr_group,
            'model_group_orig': vinfo.get('model_group_orig', ''),
            'model_name': vinfo.get('model_name', ''),
            'spec_id': spec_id,
            'analysis_subgroup': subgroup,
        }

        # Copy SQL columns
        for col in col_names:
            if col == 'vehicle_id':
                continue
            val = row[col_idx[col]]
            if val is None:
                result[col] = ''
            elif isinstance(val, float):
                result[col] = round(val, 6)
            else:
                result[col] = val

        results.append(result)

    # Write CSV
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=output_fields)
        writer.writeheader()
        writer.writerows(results)

    elapsed = time.time() - t0
    print(f"\n=== v10 Profile Extraction Complete ===", flush=True)
    print(f"  Output: {args.out} ({len(results)} vehicles)", flush=True)
    print(f"  Time: {elapsed:.1f}s", flush=True)

    # Summary by manufacturer group
    from collections import Counter
    mfg_counts = Counter(r['manufacturer_group'] for r in results)
    sub_counts = Counter(r['analysis_subgroup'] for r in results)

    print(f"\n  By manufacturer group:", flush=True)
    for mg, n in sorted(mfg_counts.items(), key=lambda x: -x[1]):
        print(f"    {mg}: {n}", flush=True)

    print(f"\n  By analysis subgroup:", flush=True)
    for sg, n in sorted(sub_counts.items(), key=lambda x: -x[1]):
        print(f"    {sg}: {n}", flush=True)

    # SAC quality check
    sac_ok = sum(1 for r in results if r.get('sac_range') and float(r['sac_range']) > 10)
    sac_zero = sum(1 for r in results if not r.get('sac_range') or float(r.get('sac_range', 0)) <= 1)
    print(f"\n  SAC quality: {sac_ok} normal, {sac_zero} broken/zero", flush=True)


if __name__ == '__main__':
    main()
