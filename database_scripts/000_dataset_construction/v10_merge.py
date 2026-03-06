#!/usr/bin/env python3
"""
v10 Data Merge: profiles + health + BMS SOH → v10_merged.csv
=============================================================
Combines:
  - v10_profiles.csv (usage profiles with manufacturer info)
  - v10_health.csv (health indicators: DCIR, dQ, kWh/%SOC, thermal, cell_v)
  - vehicle_soh table (BMS SOH, for Group A comparison only)

Output: data/v10_merged.csv

Usage:
  cd ~/papers/battery_epidemiology
  python3 scripts/v10_merge.py
"""
import csv
import sys
import os
import argparse
import psycopg2

DB = dict(host='DB_HOST', port=DB_PORT, dbname='evcheck_test',
          user='DB_USER', password='DB_PASSWORD')


def main():
    parser = argparse.ArgumentParser(description='v10 merge profiles + health + BMS SOH')
    parser.add_argument('--profiles', default='data/v10_profiles.csv')
    parser.add_argument('--health', default='data/v10_health.csv')
    parser.add_argument('--out', default='data/v10_merged.csv')
    args = parser.parse_args()

    # 1. Load profiles
    profiles = {}
    profile_fields = []
    with open(args.profiles) as f:
        reader = csv.DictReader(f)
        profile_fields = list(reader.fieldnames)
        for row in reader:
            profiles[row['vehicle_id']] = dict(row)
    print(f"Loaded {len(profiles)} profiles", flush=True)

    # 2. Load health
    health = {}
    health_fields = []
    with open(args.health) as f:
        reader = csv.DictReader(f)
        health_fields = [h for h in reader.fieldnames if h not in ('vehicle_id', 'cell_count')]
        for row in reader:
            health[row['vehicle_id']] = dict(row)
    print(f"Loaded {len(health)} health records", flush=True)

    # 3. Load BMS SOH from DB
    print("Loading BMS SOH from vehicle_soh...", flush=True)
    conn = psycopg2.connect(**DB)
    cur = conn.cursor()
    cur.execute('SELECT vehicle_id, soh FROM vehicle_soh WHERE soh IS NOT NULL')
    bms_soh = {}
    for cid, soh in cur.fetchall():
        bms_soh[cid] = int(soh)
    cur.close()
    conn.close()
    print(f"  {len(bms_soh)} vehicles with BMS SOH", flush=True)

    # 4. Merge
    merged_fields = profile_fields + health_fields + ['bms_soh']
    merged = []
    n_with_health = 0
    n_with_soh = 0

    for cid, prof in profiles.items():
        row = dict(prof)

        # Merge health
        if cid in health:
            for hf in health_fields:
                row[hf] = health[cid].get(hf, '')
            n_with_health += 1
        else:
            for hf in health_fields:
                row[hf] = ''

        # Merge BMS SOH
        row['bms_soh'] = bms_soh.get(cid, '')
        if cid in bms_soh:
            n_with_soh += 1

        merged.append(row)

    # Write output
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=merged_fields)
        writer.writeheader()
        writer.writerows(merged)

    print(f"\n=== v10 Merge Complete ===", flush=True)
    print(f"  Output: {args.out} ({len(merged)} vehicles)", flush=True)
    print(f"  With health: {n_with_health}", flush=True)
    print(f"  With BMS SOH: {n_with_soh}", flush=True)

    # Summary by group
    from collections import Counter
    group_counts = Counter()
    group_soh = Counter()
    group_dq = Counter()
    for row in merged:
        mg = row.get('manufacturer_group', 'Unknown')
        group_counts[mg] += 1
        if row.get('bms_soh'):
            group_soh[mg] += 1
        if row.get('dq_median'):
            group_dq[mg] += 1

    print(f"\n  By manufacturer group:", flush=True)
    for mg in sorted(group_counts.keys()):
        print(f"    {mg}: {group_counts[mg]} total, "
              f"{group_soh[mg]} with SOH, {group_dq[mg]} with dQ", flush=True)

    # By subgroup
    sub_counts = Counter()
    for row in merged:
        sg = row.get('analysis_subgroup', 'Unknown')
        sub_counts[sg] += 1

    print(f"\n  By analysis subgroup:", flush=True)
    for sg, n in sorted(sub_counts.items(), key=lambda x: -x[1]):
        print(f"    {sg}: {n}", flush=True)


if __name__ == '__main__':
    main()
