#!/usr/bin/env python3
"""
v11 Paper Figures — Battery Epidemiology (v2: improved explanatory power)
"Model-dependent unreliability of battery health indicators"

Changes from v1:
- fig1(b): annotation repositioned, MEB "No SOH" with hatched N/A marker, y-axis labels clarified
- fig2(c): realistic CC charging curve (sigmoid-like), better annotation
- fig2(b): distinct colors for inter/intra (not just opacity)
- fig3: Commercial amber (not green), MEB panel uses strip plot with N/A watermark, panel(f) allows negative rho
- fig4(b): improved color contrast, clearer labels
- fig5(c): absolute delta instead of misleading percentages
- fig7(a): allows negative R2 bars
- fig7(b): y-axis 50-100 to show variation
- Standardized subgroup labels and ordering across all figures
"""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from scipy import stats
import warnings
warnings.filterwarnings('ignore')
import os

# ── Config ──
# ── Analyses paths (sub-project based) ──
BASE = os.path.dirname(os.path.abspath(__file__))
ANALYSES = os.path.join(BASE, 'analyses')
DATA_DIR = os.path.join(ANALYSES, '000_0218_dataset_construction', 'data')
# Each fig function saves to the appropriate sub-project figures/ dir
# Default FIG_DIR for backward compat
FIG_DIR = '/tmp/battery_figures_staging'
os.makedirs(FIG_DIR, exist_ok=True)


# Style
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'xtick.major.size': 4,
    'ytick.major.size': 4,
    'lines.linewidth': 1.5,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

COLORS = {
    'EV6': '#2196F3',       # blue
    'IONIQ5': '#4CAF50',    # green
    'Commercial': '#FF9800', # orange
    'Niro_Kona': '#9C27B0',  # purple
    'MEB': '#F44336',        # red
    'Niro_Kona_98S': '#9C27B0',
    'Commercial_90S': '#FF9800',
    'EV6_platform': '#2196F3',
    'MEB_96S': '#F44336',
}

# Standardized short labels — used consistently across all figures
SHORT_LABELS = {
    'EV6_platform': 'E-GMP 192S',
    'IONIQ5': 'E-GMP 180S',
    'Commercial_90S': 'Comm.',
    'Niro_Kona_98S': 'Niro',
    'MEB_96S': 'MEB',
    'EV6': 'E-GMP 192S',
    'Commercial': 'Comm.',
    'Niro_Kona': 'Niro',
    'MEB': 'MEB',
}

# Standard subgroup order (consistent across all figures)
STD_ORDER = ['EV6_platform', 'IONIQ5', 'Commercial_90S', 'Niro_Kona_98S', 'MEB_96S']
STD_ORDER_SHORT = ['E-GMP 192S', 'E-GMP 180S', 'Comm.', 'Niro', 'MEB']

# Rigorous CC-filtered rho(dQ, SOH) from 001 sub-project (strict voltage window,
# current CV<25%, temp 10-35C). These match Table 1 and override merged-data rho
# to ensure figure annotations are consistent with paper text.
# Format: {stat_key: (rho, rho_p, n_with_soh)}
RIGOROUS_RHO = {
    'EV6': (0.103, 0.534, 39),
    'IONIQ5': (0.619, 0.005, 19),
    'Commercial': (0.242, 0.215, 28),
    'Niro_Kona': (0.168, 0.442, 23),
}


def load_data():
    """Load all result files."""
    merged = pd.read_csv(f'{DATA_DIR}/v10_merged.csv')

    with open(f'{ANALYSES}/001_0220_dq_rigorous_comparison/data/v10_dq_rigorous_v2.json') as f:
        rigorous = json.load(f)

    with open(f'{ANALYSES}/002_0220_multiwindow_consistency/data/v10_multiwindow_consistency.json') as f:
        multiwindow = json.load(f)

    with open(f'{ANALYSES}/004_0224_wdf_usage_patterns/data/v10_results.json') as f:
        v10_results = json.load(f)

    # Try loading dQ phase results
    phase_results = {}
    for p in [4, 5, 6, 7, 8]:
        try:
            with open(f'{ANALYSES}/005_0225_dqdv_peak_universal_marker/data/v10_dq_phase{p}_results.json') as f:
                phase_results[f'phase{p}'] = json.load(f)
        except FileNotFoundError:
            pass

    return merged, rigorous, multiwindow, v10_results, phase_results


def compute_merged_soh_stats(merged):
    """Compute dQ vs SOH statistics from merged data."""
    results = {}
    sg_mapping = {
        'Commercial': 'Commercial_90S',
        'EV6': 'EV6_platform',
        'Niro_Kona': 'Niro_Kona_98S',
        'IONIQ5': 'IONIQ5',
        'MEB': 'MEB_96S',
    }
    for rig_key, merged_key in sg_mapping.items():
        sub = merged[merged.analysis_subgroup == merged_key]
        both = sub.dropna(subset=['dq_median', 'bms_soh'])

        dq_all = sub['dq_median'].dropna()
        soh_all = sub['bms_soh'].dropna()

        dq_gap_pct = None
        if len(dq_all) > 5:
            p10, p90 = np.percentile(dq_all, [10, 90])
            mean_dq = dq_all.mean()
            dq_gap_pct = (p90 - p10) / mean_dq * 100 if mean_dq > 0 else 0

        soh_gap = None
        pct_100 = None
        if len(soh_all) > 5:
            soh_gap = np.percentile(soh_all, 90) - np.percentile(soh_all, 10)
            pct_100 = (soh_all == 100).sum() / len(soh_all) * 100

        rho = None
        rho_p = None
        if len(both) > 5:
            rho, rho_p = stats.spearmanr(both['dq_median'], both['bms_soh'])

        results[rig_key] = {
            'n_dq': len(dq_all),
            'n_soh': len(soh_all),
            'n_both': len(both),
            'dq_gap_pct': dq_gap_pct,
            'soh_gap': soh_gap,
            'pct_soh_100': pct_100,
            'rho': rho,
            'rho_p': rho_p,
        }
    return results


# ═══════════════════════════════════════════════
# Figure 1: Dataset Overview + SOH Landscape
# ═══════════════════════════════════════════════
def fig1_dataset_overview(merged, merged_stats):
    """Generate fig1 as separate panels for flexible PPT placement."""

    # ── Fig 1a: Fleet Composition (standalone) ──
    fig, ax = plt.subplots(1, 1, figsize=(7, 5))

    mfr_groups = merged.groupby('manufacturer_group').size()
    # Merge Genesis into HK
    hk_total = mfr_groups.get('HK', 0) + mfr_groups.get('Genesis', 0)
    av_total = mfr_groups.get('AV', 0)
    tesla_total = mfr_groups.get('Tesla', 0)
    other_total = len(merged) - hk_total - av_total - tesla_total

    bar_labels = ['Hyundai/Kia/Genesis\n(NMC)', 'Audi/VW\n(NMC-MEB)', 'Tesla\n(NCA, excluded)', 'Others']
    bar_values = [hk_total, av_total, tesla_total, other_total]
    bar_colors = ['#2196F3', '#E53935', '#BDBDBD', '#9E9E9E']

    bars = ax.bar(bar_labels, bar_values,
                  color=bar_colors, edgecolor='black', linewidth=0.5, alpha=0.85)
    for bar, val in zip(bars, bar_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 8,
                f'{val}', ha='center', fontsize=11, fontweight='bold')

    # Mark Tesla as excluded
    ax.text(2, tesla_total + 25, 'SAC fault\n(excluded)', ha='center',
            fontsize=9, color='#D32F2F', fontweight='bold')

    ax.set_ylabel('Number of Vehicles')
    ax.set_title('Fleet Composition (n=1,114)')
    ax.set_ylim(0, max(bar_values) * 1.15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(f'{ANALYSES}/009_0220_dataset_overview_figures/figures/fig1a_fleet_composition.png')
    plt.savefig(f'{ANALYSES}/009_0220_dataset_overview_figures/figures/fig1a_fleet_composition.pdf')
    plt.close()

    # ── Fig 1b: R² Information Loss (standalone) ──
    fig, ax = plt.subplots(1, 1, figsize=(7, 5))

    groups = ['E-GMP 192S', 'E-GMP 180S', 'Comm.', 'Niro', 'MEB']
    sg_keys = ['EV6', 'IONIQ5', 'Commercial', 'Niro_Kona', 'MEB']

    r2_vals = []
    rho_vals = []
    rho_p_vals = []
    has_soh = []
    for k in sg_keys:
        # Use rigorous rho if available (Table 1 consistency)
        if k in RIGOROUS_RHO:
            rho = RIGOROUS_RHO[k][0]
            rho_p = RIGOROUS_RHO[k][1]
        else:
            rho = merged_stats[k]['rho']
            rho_p = merged_stats[k].get('rho_p', None)
        rho_vals.append(rho)
        rho_p_vals.append(rho_p)
        if rho is not None:
            r2_vals.append(rho ** 2 * 100)
            has_soh.append(True)
        else:
            r2_vals.append(0)
            has_soh.append(False)

    x = np.arange(len(groups))

    bar_colors = []
    for i, (r2, soh_flag) in enumerate(zip(r2_vals, has_soh)):
        if not soh_flag:
            bar_colors.append('#BDBDBD')
        elif r2 < 5:
            bar_colors.append('#E53935')
        elif r2 < 25:
            bar_colors.append('#FFA726')
        else:
            bar_colors.append('#66BB6A')

    bars = ax.bar(x, r2_vals, color=bar_colors, alpha=0.85,
                  edgecolor='black', linewidth=0.5, width=0.6)

    if not has_soh[-1]:
        bars[-1].set_hatch('///')
        bars[-1].set_edgecolor('#D32F2F')
        bars[-1].set_linewidth(1.5)
        ax.text(x[-1], 2, 'SOH not\nprovided', ha='center', va='bottom',
                fontsize=8, fontweight='bold', color='#D32F2F')

    for i, (r2, rho, rho_p) in enumerate(zip(r2_vals, rho_vals, rho_p_vals)):
        if rho is not None:
            if rho_p is not None and rho_p < 0.001: sig = '***'
            elif rho_p is not None and rho_p < 0.05: sig = '*'
            else: sig = ' (ns)'
            y_pos = max(r2, 0) + 2
            direction = ''
            if rho < 0: direction = ' (inverse!)'
            ax.text(i, y_pos, f'\u03c1={rho:.2f}{sig}\nR\u00b2={r2:.1f}%{direction}',
                    ha='center', fontsize=8, fontweight='bold',
                    color='#D32F2F' if r2 < 10 else '#F57F17')

    ax.axhline(y=50, color='#388E3C', linestyle='--', linewidth=1.5, alpha=0.5)
    ax.axhline(y=100, color='#1565C0', linestyle=':', linewidth=1, alpha=0.3)
    ax.set_ylabel('BMS SOH Tracking (Spearman \u03c1\u00b2, %)')
    ax.set_title('BMS SOH Tracking by Platform')
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9)
    ax.set_ylim(0, 110)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(f'{ANALYSES}/001_0220_dq_rigorous_comparison/figures/fig1b_soh_r2.png')
    plt.savefig(f'{ANALYSES}/001_0220_dq_rigorous_comparison/figures/fig1b_soh_r2.pdf')
    plt.close()

    # Also keep combined for paper
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    bars = ax.bar(bar_labels, bar_values,
                  color=bar_colors, edgecolor='black', linewidth=0.5, alpha=0.85)
    for bar, val in zip(bars, bar_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 8,
                f'{val}', ha='center', fontsize=11, fontweight='bold')
    ax.text(2, tesla_total + 25, 'SAC fault\n(excluded)', ha='center',
            fontsize=9, color='#D32F2F', fontweight='bold')
    ax.set_ylabel('Number of Vehicles')
    ax.set_title('(a) Fleet Composition (n=1,114)')
    ax.set_ylim(0, max(bar_values) * 1.15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax = axes[1]
    bars = ax.bar(x, r2_vals, color=bar_colors, alpha=0.85,
                  edgecolor='black', linewidth=0.5, width=0.6)
    if not has_soh[-1]:
        bars[-1].set_hatch('///')
        bars[-1].set_edgecolor('#D32F2F')
        bars[-1].set_linewidth(1.5)
        ax.text(x[-1], 2, 'SOH not\nprovided', ha='center', va='bottom',
                fontsize=8, fontweight='bold', color='#D32F2F')
    for i, (r2, rho, rho_p) in enumerate(zip(r2_vals, rho_vals, rho_p_vals)):
        if rho is not None:
            if rho_p is not None and rho_p < 0.001: sig = '***'
            elif rho_p is not None and rho_p < 0.05: sig = '*'
            else: sig = ' (ns)'
            y_pos = max(r2, 0) + 2
            direction = ''
            if rho < 0: direction = ' (inverse!)'
            ax.text(i, y_pos, f'\u03c1={rho:.2f}{sig}\nR\u00b2={r2:.1f}%{direction}',
                    ha='center', fontsize=8, fontweight='bold',
                    color='#D32F2F' if r2 < 10 else '#F57F17')
    ax.axhline(y=50, color='#388E3C', linestyle='--', linewidth=1.5, alpha=0.5)
    ax.axhline(y=100, color='#1565C0', linestyle=':', linewidth=1, alpha=0.3)
    ax.set_ylabel('BMS SOH Tracking (Spearman \u03c1\u00b2, %)')
    ax.set_title('(b) BMS SOH Tracking by Platform')
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9)
    ax.set_ylim(0, 110)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(f'{ANALYSES}/009_0220_dataset_overview_figures/figures/fig1_dataset_soh_landscape.png')
    plt.savefig(f'{ANALYSES}/009_0220_dataset_overview_figures/figures/fig1_dataset_soh_landscape.pdf')
    plt.close()
    print("  Fig 1a: Fleet composition (standalone)")
    print("  Fig 1b: SOH R² information loss (standalone)")
    print("  Fig 1: Combined (for paper)")


# ═══════════════════════════════════════════════
# Figure 2: dQ Methodology Validation
# ═══════════════════════════════════════════════
def fig2_methodology_validation(multiwindow, rigorous):
    """Fig 2: Methodology validation — (a) Multi-window + (b) dQ concept."""

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={'width_ratios': [1.2, 1]})

    # ── Panel A: Multi-Window Consistency ──
    ax = axes[0]

    groups_order = ['EV6', 'IONIQ5', 'Commercial', 'MEB', 'Niro_Kona']
    medians = []
    pct_below_5 = []
    labels_a = []
    colors_a = []

    for g in groups_order:
        if g in multiwindow:
            d = multiwindow[g]
            medians.append(d['ratio_cv_median'])
            pct_below_5.append(d['pct_below_5'])
            labels_a.append(SHORT_LABELS.get(g, g))
            colors_a.append(COLORS.get(g, '#888'))

    x_a = np.arange(len(labels_a))
    bars = ax.bar(x_a, medians, color=colors_a, edgecolor='black', linewidth=0.5, alpha=0.8)

    ax.axhline(y=5.0, color='red', linestyle='--', linewidth=1.5, label='5% threshold')

    for i, (med, pct) in enumerate(zip(medians, pct_below_5)):
        ax.text(i, med + 0.3, f'{pct:.0f}% below 5%', ha='center', fontsize=8,
                fontweight='bold', color='#333')

    ax.set_ylabel('Pairwise dQ Ratio CV (%)')
    ax.set_title('(a) Multi-Window Consistency')
    ax.set_xticks(x_a)
    ax.set_xticklabels(labels_a, fontsize=9)
    ax.legend(fontsize=9)
    ax.set_ylim(0, 10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # ── Panel B: CC Charging dQ Concept (was Panel C) ──
    ax = axes[1]

    # Realistic CC charging curve: sigmoid-like (OCV of NMC cell)
    t = np.linspace(0, 120, 600)
    v_cc = 3.3 + 0.65 / (1 + np.exp(-0.06 * (t - 40))) + 0.15 / (1 + np.exp(-0.1 * (t - 95)))
    v = np.minimum(v_cc, 4.2)
    cv_start = np.where(v >= 4.19)[0]
    if len(cv_start) > 0:
        cv_idx = cv_start[0]
        v[cv_idx:] = 4.2

    ax.plot(t, v, 'b-', linewidth=2, label='Cell voltage')

    # Highlight the dQ measurement window
    v_lo, v_hi = 3.6, 3.9
    mask = (v >= v_lo) & (v <= v_hi)
    ax.fill_between(t, v_lo, v_hi, where=mask, alpha=0.3, color='#4CAF50')
    ax.axhline(y=v_lo, color='green', linestyle=':', linewidth=1, alpha=0.6)
    ax.axhline(y=v_hi, color='green', linestyle=':', linewidth=1, alpha=0.6)

    if mask.any():
        ax.text(t[mask][-1] + 2, v_lo, f'{v_lo}V', fontsize=8, color='green', va='center')
        ax.text(t[mask][-1] + 2, v_hi, f'{v_hi}V', fontsize=8, color='green', va='center')

    t_mid = t[mask].mean() if mask.any() else 50
    ax.annotate('dQ = charge accumulated\nin this voltage window',
                xy=(t_mid, (v_lo + v_hi)/2), xytext=(80, 3.50),
                arrowprops=dict(arrowstyle='->', color='#2E7D32', lw=1.5),
                fontsize=9, color='#2E7D32', ha='center',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#E8F5E9', edgecolor='#2E7D32', alpha=0.9))

    if len(cv_start) > 0:
        ax.axvline(x=t[cv_idx], color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
        ax.text(t[cv_idx] - 15, 4.25, 'CC', fontsize=9, ha='center', color='#333', fontweight='bold')
        ax.text(t[cv_idx] + 8, 4.25, 'CV', fontsize=9, ha='center', color='#999', fontweight='bold')

    ax.set_xlabel('Time (min)')
    ax.set_ylabel('Cell Voltage (V)')
    ax.set_title('(b) CC Charging Session \u2014 dQ Measurement')
    ax.set_ylim(3.2, 4.35)
    ax.legend(fontsize=9, loc='lower right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(f'{ANALYSES}/002_0220_multiwindow_consistency/figures/fig2_methodology_validation.png', bbox_inches='tight')
    plt.savefig(f'{ANALYSES}/002_0220_multiwindow_consistency/figures/fig2_methodology_validation.pdf', bbox_inches='tight')
    plt.close()
    print("  Fig 2: (a) Multi-window + (b) dQ concept (Signal/Noise panel removed)")



# ═══════════════════════════════════════════════
# Figure 3: THE KILLER FIGURE — SOH Inconsistency
# v4: IQR outlier removal + jitter + marginal histogram
#     Split into fig3a (top 3) and fig3b (bottom 3) for PPT layout
# ═══════════════════════════════════════════════
def _filter_soh_outliers(df):
    """Remove SOH outliers using IQR method. For IQR=0 (extreme concentration), use P5."""
    soh = df['bms_soh']
    q1, q3 = soh.quantile(0.25), soh.quantile(0.75)
    iqr = q3 - q1
    if iqr > 0:
        lo_fence = q1 - 1.5 * iqr
    else:
        # IQR=0 means extreme concentration; use 5th percentile as floor
        lo_fence = soh.quantile(0.05)
    n_before = len(df)
    filtered = df[df['bms_soh'] >= lo_fence].copy()
    n_removed = n_before - len(filtered)
    return filtered, n_removed, lo_fence


def _draw_scatter_with_marginal(fig, gs_cell, stat_key, merged_key, title, sub, color, rigorous_override=None):
    """Draw scatter: X=relative capacity (%), Y=BMS SOH (0-100 fixed).

    Key insight: Y-axis 0-100 shows BMS SOH barely moves (clustered near 100),
    while X-axis relative capacity shows 12-25% real variation.
    This visual contrast makes the BMS unreliability immediately obvious.
    """
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    ax = fig.add_subplot(gs_cell)
    has_both = sub.dropna(subset=['dq_median', 'bms_soh'])

    if len(has_both) < 3:
        ax.set_title(title, fontsize=10)
        return ax

    # ── IQR outlier removal ──
    filtered, n_removed, lo_fence = _filter_soh_outliers(has_both)

    dq = filtered['dq_median'].values
    soh = filtered['bms_soh'].values

    # ── Normalize dQ to relative capacity (%) ──
    # P90 = approximate "healthy/new" reference
    p90_dq = np.percentile(dq, 90)
    if p90_dq > 0:
        dq_pct = dq / p90_dq * 100
    else:
        dq_pct = dq

    # Compute rho from ALL data (before IQR filter) for consistent reporting
    all_dq = has_both['dq_median'].values
    all_soh = has_both['bms_soh'].values
    all_p90 = np.percentile(all_dq, 90) if len(all_dq) > 0 else 1
    all_dq_pct = all_dq / all_p90 * 100 if all_p90 > 0 else all_dq
    rho, rho_p = stats.spearmanr(all_dq_pct, all_soh) if len(has_both) > 5 else (0, 1)

    # Override with rigorous CC-filtered values if available (Table 1 consistency)
    if rigorous_override is None and stat_key in RIGOROUS_RHO:
        rigorous_override = RIGOROUS_RHO[stat_key]
    if rigorous_override is not None:
        rho, rho_p = rigorous_override[0], rigorous_override[1]
    n_filt = len(filtered)
    p10_pct, p90_pct = np.percentile(dq_pct, [10, 90])
    dq_gap_pct = p90_pct - p10_pct  # already in percentage points

    # Small jitter on SOH for overlapping integer values
    np.random.seed(42 + len(dq))
    soh_jittered = soh + np.random.uniform(-0.3, 0.3, len(soh))

    # Scatter
    ax.scatter(dq_pct, soh_jittered, c=color, alpha=0.6,
               edgecolors='black', linewidths=0.3, s=30, zorder=3)

    # Regression line
    slope, intercept, r_val, p_val, std_err = stats.linregress(dq_pct, soh)
    x_fit = np.linspace(dq_pct.min(), dq_pct.max(), 100)
    ax.plot(x_fit, slope * x_fit + intercept, 'k--', linewidth=1, alpha=0.5, zorder=2)

    # ── Y-axis: 0-100 fixed (key: shows BMS SOH barely moves) ──
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 20, 40, 60, 80, 100])

    # ── X-axis: relative capacity ──
    ax.set_xlabel('Relative Capacity (%)')
    ax.set_ylabel('BMS SOH (%)')
    ax.set_title(title, fontsize=10)

    # X-axis range
    x_lo = max(dq_pct.min() - 3, 60)
    x_hi = min(dq_pct.max() + 3, 115)
    ax.set_xlim(x_lo, x_hi)

    # Visual emphasis: shade the capacity spread range
    ax.axvspan(p10_pct, p90_pct, alpha=0.08, color=color, zorder=0)

    # Arrow annotation showing the spread (at bottom of chart)
    arrow_y = 8
    ax.annotate('', xy=(p10_pct, arrow_y), xytext=(p90_pct, arrow_y),
                arrowprops=dict(arrowstyle='<->', color='#D32F2F', lw=2))
    ax.text((p10_pct + p90_pct) / 2, 14,
            f'{dq_gap_pct:.0f}%p gap',
            ha='center', fontsize=9, fontweight='bold', color='#D32F2F')

    # Stats text box
    sig_str = ''
    if rho_p < 0.001: sig_str = '***'
    elif rho_p < 0.01: sig_str = '**'
    elif rho_p < 0.05: sig_str = '*'
    else: sig_str = ' (ns)'

    outlier_note = f' ({n_removed} outliers removed)' if n_removed > 0 else ''
    if rigorous_override is not None:
        n_cc = rigorous_override[2]
        textstr = f'n = {n_filt} (n$_{{CC}}$ = {n_cc})\n\u03c1 = {rho:.3f}{sig_str} [CC-filtered]'
    else:
        textstr = f'n = {n_filt}{outlier_note}\n\u03c1 = {rho:.3f}{sig_str}'
    box_color = '#FFCDD2' if abs(rho) < 0.3 else '#FFF9C4'
    props = dict(boxstyle='round', facecolor=box_color, alpha=0.8)
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=8,
            verticalalignment='top', bbox=props)

    # Count at SOH=100 annotation
    n_at_100 = int((soh == 100).sum())
    if n_at_100 > 0:
        ax.text(0.97, 0.97, f'{n_at_100}/{len(soh)} at SOH=100',
                transform=ax.transAxes, fontsize=7, ha='right', va='top',
                color='#E65100', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='#FFF8E1',
                          edgecolor='#E65100', alpha=0.8))

    # ── Right-side marginal: SOH histogram (dramatic at 0-100 scale) ──
    divider = make_axes_locatable(ax)
    ax_hist = divider.append_axes("right", size="15%", pad=0.05)

    # Use fixed bins across 0-100
    bins = np.arange(-0.5, 101.5, 2)
    counts, edges = np.histogram(soh, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2

    ax_hist.barh(centers, counts, height=1.8, color=color, alpha=0.6,
                 edgecolor='black', linewidth=0.3)
    ax_hist.set_ylim(0, 105)
    ax_hist.set_yticks([])
    ax_hist.set_xlabel('Count', fontsize=7)
    ax_hist.tick_params(axis='x', labelsize=6)
    ax_hist.spines['top'].set_visible(False)
    ax_hist.spines['right'].set_visible(False)
    ax_hist.spines['left'].set_visible(False)

    return ax


def fig3_soh_inconsistency(merged, merged_stats):
    """Generate fig3 as TWO separate images for PPT (top row + bottom row)."""

    panels_top = [
        ('Commercial', 'Commercial_90S', '(a) Commercial (Porter/Bongo)'),
        ('EV6', 'EV6_platform', '(b) E-GMP 192S'),
        ('Niro_Kona', 'Niro_Kona_98S', '(c) Niro / Kona'),
    ]
    panels_bottom = [
        ('IONIQ5', 'IONIQ5', '(d) E-GMP 180S'),
        ('MEB', 'MEB_96S', '(e) Audi Q4 / VW ID.4 (MEB)'),
    ]

    # ── Top row: 3 scatter panels ──
    fig_top = plt.figure(figsize=(16, 5))
    gs_top = gridspec.GridSpec(1, 3, wspace=0.4)

    for idx, (stat_key, merged_key, title) in enumerate(panels_top):
        sub = merged[merged.analysis_subgroup == merged_key].copy()
        color = COLORS.get(stat_key, '#888')
        _draw_scatter_with_marginal(fig_top, gs_top[0, idx], stat_key, merged_key, title, sub, color)

    fig_top.tight_layout()
    fig_top.savefig(f'{ANALYSES}/001_0220_dq_rigorous_comparison/figures/fig3a_soh_scatter_top.png')
    fig_top.savefig(f'{ANALYSES}/001_0220_dq_rigorous_comparison/figures/fig3a_soh_scatter_top.pdf')
    plt.close(fig_top)

    # ── Bottom row: IONIQ5 + MEB + Summary bar ──
    fig_bot = plt.figure(figsize=(16, 5))
    gs_bot = gridspec.GridSpec(1, 3, wspace=0.4)

    # IONIQ5
    stat_key, merged_key, title = panels_bottom[0]
    sub = merged[merged.analysis_subgroup == merged_key].copy()
    color = COLORS.get(stat_key, '#888')
    _draw_scatter_with_marginal(fig_bot, gs_bot[0, 0], stat_key, merged_key, title, sub, color)

    # MEB — no SOH: show capacity distribution only (histogram + strip)
    stat_key, merged_key, title = panels_bottom[1]
    ms = merged_stats[stat_key]
    sub = merged[merged.analysis_subgroup == merged_key].copy()
    ax = fig_bot.add_subplot(gs_bot[0, 1])
    dq_vals = sub['dq_median'].dropna()
    if len(dq_vals) > 5:
        meb_color = COLORS.get('MEB', '#888')
        p90_meb = np.percentile(dq_vals, 90)
        dq_pct_meb = (dq_vals / p90_meb * 100).values if p90_meb > 0 else dq_vals.values
        p10_m, p90_m = np.percentile(dq_pct_meb, [10, 90])
        gap_m = p90_m - p10_m

        # Histogram of relative capacity
        bins = np.arange(int(dq_pct_meb.min()) - 2, int(dq_pct_meb.max()) + 4, 2)
        ax.hist(dq_pct_meb, bins=bins, color=meb_color, alpha=0.6,
                edgecolor='black', linewidth=0.5)

        # Strip plot on top (rug)
        np.random.seed(99)
        strip_y = np.random.uniform(-0.5, 0.5, len(dq_pct_meb))
        y_top = ax.get_ylim()[1]
        ax_strip_y = y_top * 0.92
        for xv in dq_pct_meb:
            ax.plot([xv, xv], [y_top * 0.88, y_top * 0.96], color=meb_color,
                    alpha=0.3, linewidth=0.8)

        # Arrow showing gap
        ax.annotate('', xy=(p10_m, y_top * 0.15), xytext=(p90_m, y_top * 0.15),
                    arrowprops=dict(arrowstyle='<->', color='#D32F2F', lw=2))
        ax.text((p10_m + p90_m) / 2, y_top * 0.22, f'{gap_m:.0f}%p gap',
                ha='center', fontsize=9, fontweight='bold', color='#D32F2F')

        ax.set_xlabel('Relative Capacity (%)')
        ax.set_ylabel('Vehicle Count')
        ax.set_title(title, fontsize=10)

        # "NO SOH" banner
        ax.text(0.5, 0.65, 'BMS SOH\nNOT PROVIDED',
                transform=ax.transAxes, fontsize=14, ha='center', va='center',
                color='#D32F2F', alpha=0.3, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='#FFCDD2',
                          edgecolor='#D32F2F', alpha=0.15))

        textstr = f'n = {ms["n_dq"]}\nCapacity spread = {gap_m:.1f}%p'
        props = dict(boxstyle='round', facecolor='#FFCDD2', alpha=0.8)
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=8,
                verticalalignment='top', bbox=props)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # Summary bar
    ax = fig_bot.add_subplot(gs_bot[0, 2])
    summary_models = ['EV6', 'IONIQ5', 'Commercial', 'Niro_Kona', 'MEB']
    summary_labels = ['E-GMP 192S', 'E-GMP 180S', 'Comm.', 'Niro', 'MEB']
    x = np.arange(len(summary_models))

    for i, (k, label) in enumerate(zip(summary_models, summary_labels)):
        ms = merged_stats[k]
        # Use rigorous rho if available (Table 1 consistency)
        if k in RIGOROUS_RHO:
            rho = RIGOROUS_RHO[k][0]
            rho_p_val = RIGOROUS_RHO[k][1]
        else:
            rho = ms['rho']
            rho_p_val = ms.get('rho_p')
        if rho is None:
            ax.bar(i, 0, color='#BDBDBD', edgecolor='gray', linewidth=1.5, hatch='///')
            ax.text(i, 0.05, 'N/A', ha='center', fontsize=9, fontstyle='italic', color='gray')
        else:
            bar_color = '#FFCDD2' if rho < 0.3 else '#FFF9C4'
            edge_color = '#D32F2F' if rho < 0.3 else '#F57F17'
            ax.bar(i, rho, color=bar_color, edgecolor=edge_color, linewidth=1.5)
            sig = '***' if rho_p_val is not None and rho_p_val < 0.001 else \
                  '*' if rho_p_val is not None and rho_p_val < 0.05 else ''
            y_offset = 0.03 if rho >= 0 else -0.06
            ax.text(i, rho + y_offset, f'\u03c1={rho:.2f}{sig}', ha='center', fontsize=7,
                    color='#D32F2F' if rho < 0.3 else '#333')
            # Add unfiltered rho annotation for IONIQ5
            if k == "IONIQ5":
                ax.text(i, -0.15, "(unfilt: \u03c1=\u22120.18)", ha="center", fontsize=6,
                        color="#888", fontstyle="italic")

    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.axhline(y=0.5, color='#388E3C', linestyle='--', linewidth=1.5, alpha=0.7,
               label='Moderate correlation (\u03c1=0.5)')
    ax.set_ylabel('\u03c1(dQ, BMS SOH)')
    ax.set_title('(f) SOH Reliability Summary', fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(summary_labels, fontsize=9)
    ax.set_ylim(-0.3, 0.7)
    ax.legend(fontsize=7, loc='upper left')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig_bot.tight_layout()
    fig_bot.savefig(f'{ANALYSES}/001_0220_dq_rigorous_comparison/figures/fig3b_soh_scatter_bottom.png')
    fig_bot.savefig(f'{ANALYSES}/001_0220_dq_rigorous_comparison/figures/fig3b_soh_scatter_bottom.pdf')
    plt.close(fig_bot)

    # Also save combined for paper (not PPT)
    print("  Fig 3a: SOH scatter top (Comm, EV6, Niro)")
    print("  Fig 3b: SOH scatter bottom (IONIQ5, MEB, Summary)")

    # === 추가: PPT용 재배치 그림 ===
    fig3_scatter_4panel(merged, merged_stats)

    # === Combined fig3 for paper (top + bottom stacked) ===
    from matplotlib.backends.backend_pdf import PdfPages
    fig_combined = plt.figure(figsize=(16, 10))
    gs_combined = gridspec.GridSpec(2, 3, wspace=0.4, hspace=0.35)

    # Top row: Commercial, EV6, Niro
    for idx, (stat_key, merged_key, title) in enumerate(panels_top):
        sub = merged[merged.analysis_subgroup == merged_key].copy()
        color = COLORS.get(stat_key, '#888')
        _draw_scatter_with_marginal(fig_combined, gs_combined[0, idx], stat_key, merged_key, title, sub, color)

    # Bottom row: IONIQ5 scatter
    stat_key, merged_key, title = panels_bottom[0]
    sub = merged[merged.analysis_subgroup == merged_key].copy()
    color = COLORS.get(stat_key, '#888')
    _draw_scatter_with_marginal(fig_combined, gs_combined[1, 0], stat_key, merged_key, title, sub, color)

    # Bottom middle: MEB histogram (no SOH)
    stat_key, merged_key, title = panels_bottom[1]
    ms_meb = merged_stats[stat_key]
    sub_meb = merged[merged.analysis_subgroup == merged_key].copy()
    ax_meb = fig_combined.add_subplot(gs_combined[1, 1])
    dq_vals_c = sub_meb['dq_median'].dropna()
    if len(dq_vals_c) > 5:
        meb_c = COLORS.get('MEB', '#888')
        p90_c = np.percentile(dq_vals_c, 90)
        dq_pct_c = (dq_vals_c / p90_c * 100).values if p90_c > 0 else dq_vals_c.values
        p10_c, p90_c2 = np.percentile(dq_pct_c, [10, 90])
        gap_c = p90_c2 - p10_c
        bins_c = np.arange(int(dq_pct_c.min()) - 2, int(dq_pct_c.max()) + 4, 2)
        ax_meb.hist(dq_pct_c, bins=bins_c, color=meb_c, alpha=0.6, edgecolor='black', linewidth=0.5)
        y_top_c = ax_meb.get_ylim()[1]
        for xv in dq_pct_c:
            ax_meb.plot([xv, xv], [y_top_c * 0.88, y_top_c * 0.96], color=meb_c, alpha=0.3, linewidth=0.8)
        ax_meb.annotate('', xy=(p10_c, y_top_c * 0.15), xytext=(p90_c2, y_top_c * 0.15),
                    arrowprops=dict(arrowstyle='<->', color='#D32F2F', lw=2))
        ax_meb.text((p10_c + p90_c2) / 2, y_top_c * 0.22, f'{gap_c:.0f}%p gap',
                ha='center', fontsize=9, fontweight='bold', color='#D32F2F')
        ax_meb.set_xlabel('Relative Capacity (%)')
        ax_meb.set_ylabel('Vehicle Count')
        ax_meb.set_title(title, fontsize=10)
        ax_meb.text(0.5, 0.65, 'BMS SOH\nNOT PROVIDED',
                transform=ax_meb.transAxes, fontsize=14, ha='center', va='center',
                color='#D32F2F', alpha=0.3, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='#FFCDD2', edgecolor='#D32F2F', alpha=0.15))
        textstr_c = f'n = {ms_meb["n_dq"]}\nCapacity spread = {gap_c:.1f}%p'
        ax_meb.text(0.02, 0.98, textstr_c, transform=ax_meb.transAxes, fontsize=8,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='#FFCDD2', alpha=0.8))
        ax_meb.spines['top'].set_visible(False)
        ax_meb.spines['right'].set_visible(False)

    # Bottom right: Summary bar
    ax_sum = fig_combined.add_subplot(gs_combined[1, 2])
    sum_models = ['EV6', 'IONIQ5', 'Commercial', 'Niro_Kona', 'MEB']
    sum_labels = ['E-GMP 192S', 'E-GMP 180S', 'Comm.', 'Niro', 'MEB']
    x_sum = np.arange(len(sum_models))
    for i, (k, label) in enumerate(zip(sum_models, sum_labels)):
        ms_s = merged_stats[k]
        if k in RIGOROUS_RHO:
            rho_s = RIGOROUS_RHO[k][0]
            rho_p_s = RIGOROUS_RHO[k][1]
        else:
            rho_s = ms_s['rho']
            rho_p_s = ms_s.get('rho_p')
        if rho_s is None:
            ax_sum.bar(i, 0, color='#BDBDBD', edgecolor='gray', linewidth=1.5, hatch='///')
            ax_sum.text(i, 0.05, 'N/A', ha='center', fontsize=9, fontstyle='italic', color='gray')
        else:
            bar_c = '#FFCDD2' if rho_s < 0.3 else '#FFF9C4'
            edge_c = '#D32F2F' if rho_s < 0.3 else '#F57F17'
            ax_sum.bar(i, rho_s, color=bar_c, edgecolor=edge_c, linewidth=1.5)
            sig_s = '***' if rho_p_s is not None and rho_p_s < 0.001 else '*' if rho_p_s is not None and rho_p_s < 0.05 else ''
            y_off = 0.03 if rho_s >= 0 else -0.06
            ax_sum.text(i, rho_s + y_off, f'\u03c1={rho_s:.2f}{sig_s}', ha='center', fontsize=7,
                    color='#D32F2F' if rho_s < 0.3 else '#333')
    ax_sum.axhline(y=0, color='black', linewidth=0.5)
    ax_sum.axhline(y=0.5, color='#388E3C', linestyle='--', linewidth=1.5, alpha=0.7,
               label='Moderate correlation (\u03c1=0.5)')
    ax_sum.set_ylabel('\u03c1(dQ, BMS SOH)')
    ax_sum.set_title('(f) SOH Reliability Summary', fontsize=10)
    ax_sum.set_xticks(x_sum)
    ax_sum.set_xticklabels(sum_labels, fontsize=9)
    ax_sum.set_ylim(-0.3, 0.7)
    ax_sum.legend(fontsize=7, loc='upper left')
    ax_sum.spines['top'].set_visible(False)
    ax_sum.spines['right'].set_visible(False)

    fig_combined.savefig(f'{ANALYSES}/001_0220_dq_rigorous_comparison/figures/fig3_soh_inconsistency.png', dpi=300, bbox_inches='tight')
    fig_combined.savefig(f'{ANALYSES}/001_0220_dq_rigorous_comparison/figures/fig3_soh_inconsistency.pdf', bbox_inches='tight')
    plt.close(fig_combined)
    print("  Fig 3 combined: SOH inconsistency (for paper)")
    fig3_meb_rho_summary(merged, merged_stats)


# ═══════════════════════════════════════════════
# Figure 4: Usage Patterns Predict Health (WDF)
# ═══════════════════════════════════════════════

def fig3_scatter_4panel(merged, merged_stats):
    """Fig 3 (PPT): 4개 SOH scatter를 2x2로 배치 — a,b,c,d"""
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(2, 2, wspace=0.35, hspace=0.35)

    panels = [
        ('Commercial_90S', '(a) Commercial (Porter/Bongo)', COLORS.get('Commercial', '#E53935')),
        ('EV6_platform', '(b) E-GMP 192S', COLORS.get('EV6', '#2196F3')),
        ('Niro_Kona_98S', '(c) Niro / Kona', COLORS.get('Niro_Kona', '#9C27B0')),
        ('IONIQ5', '(d) E-GMP 180S', COLORS.get('IONIQ5', '#4CAF50')),
    ]

    for idx, (sg, title, color) in enumerate(panels):
        row, col = divmod(idx, 2)
        sub = merged[merged['analysis_subgroup'] == sg].copy()
        _draw_scatter_with_marginal(fig, gs[row, col], sg, sg, title, sub, color)

    plt.savefig(f'{ANALYSES}/001_0220_dq_rigorous_comparison/figures/fig3_scatter_4panel.png', bbox_inches='tight')
    plt.savefig(f'{ANALYSES}/001_0220_dq_rigorous_comparison/figures/fig3_scatter_4panel.pdf', bbox_inches='tight')
    plt.close()
    print("  Fig 3 (PPT): 4-panel scatter (a,b,c,d)")


def fig3_meb_rho_summary(merged, merged_stats):
    """Fig 3 (PPT): MEB histogram + rho summary — e,f"""
    fig = plt.figure(figsize=(14, 5))
    gs = gridspec.GridSpec(1, 2, wspace=0.35, width_ratios=[1, 1])

    # ── Panel E: MEB capacity distribution (no SOH) ──
    ax = fig.add_subplot(gs[0, 0])
    meb = merged[merged['analysis_subgroup'] == 'MEB_96S'].copy()
    has_dq = meb.dropna(subset=['dq_median'])

    if len(has_dq) > 0:
        dq = has_dq['dq_median'].values
        p90 = np.percentile(dq, 90)
        dq_pct = dq / p90 * 100 if p90 > 0 else dq

        color = COLORS.get('MEB', '#E53935')
        ax.hist(dq_pct, bins=20, color=color, edgecolor='black', linewidth=0.5, alpha=0.7)

        p10_pct, p90_pct = np.percentile(dq_pct, [10, 90])
        gap = p90_pct - p10_pct
        n = len(dq_pct)

        # Stats box
        props = dict(boxstyle='round', facecolor='#FFF9C4', alpha=0.8)
        ax.text(0.02, 0.98, f'n = {n}\nCapacity spread = {gap:.1f}%p',
                transform=ax.transAxes, fontsize=10, va='top', bbox=props)

        # BMS SOH NOT PROVIDED
        ax.text(0.5, 0.55, 'BMS SOH\nNOT PROVIDED', transform=ax.transAxes,
                fontsize=16, ha='center', va='center', color='#E53935', alpha=0.5,
                fontweight='bold')

        # Gap arrow
        max_count = ax.get_ylim()[1]
        ax.annotate('', xy=(p10_pct, max_count * 0.15),
                    xytext=(p90_pct, max_count * 0.15),
                    arrowprops=dict(arrowstyle='<->', color='#D32F2F', lw=2))
        ax.text((p10_pct + p90_pct) / 2, max_count * 0.25,
                f'{gap:.0f}%p gap', ha='center', fontsize=11,
                fontweight='bold', color='#D32F2F')

    ax.set_xlabel('Relative Capacity (%)', fontsize=11)
    ax.set_ylabel('Vehicle Count', fontsize=11)
    ax.set_title('(e) Audi Q4 / VW ID.4 (MEB)', fontsize=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # ── Panel F: rho summary bar chart ──
    ax = fig.add_subplot(gs[0, 1])

    # Map analysis_subgroup keys to RIGOROUS_RHO short keys
    _RHO_KEY_MAP = {
        'EV6_platform': 'EV6',
        'IONIQ5': 'IONIQ5',
        'Commercial_90S': 'Commercial',
        'Niro_Kona_98S': 'Niro_Kona',
    }
    soh_groups = ['EV6_platform', 'IONIQ5', 'Commercial_90S', 'Niro_Kona_98S']
    soh_short = ['E-GMP 192S', 'E-GMP 180S', 'Comm.', 'Niro']
    rhos = []
    for sg in soh_groups:
        rk = _RHO_KEY_MAP.get(sg, sg)
        if rk in RIGOROUS_RHO:
            rhos.append(RIGOROUS_RHO[rk][0])
        else:
            ms = merged_stats.get(sg, {})
            rhos.append(ms.get('spearman_rho', 0) or 0)

    x = np.arange(len(soh_short) + 1)  # +1 for MEB
    labels = soh_short + ['MEB']
    rho_vals = rhos + [0]

    bar_colors = []
    for r in rho_vals[:-1]:
        if abs(r) < 0.2:
            bar_colors.append('#FFCDD2')  # red-ish = bad
        elif abs(r) < 0.4:
            bar_colors.append('#FFF9C4')  # yellow = moderate
        else:
            bar_colors.append('#FFF9C4')  # yellow = moderate
    bar_colors.append('#E0E0E0')  # gray for MEB

    bars = ax.bar(x, rho_vals, color=bar_colors, edgecolor='black', linewidth=0.5)

    # Add rho value labels
    for i, (r, sg) in enumerate(zip(rho_vals, labels)):
        if sg == 'MEB':
            ax.text(i, 0.02, 'N/A', ha='center', fontsize=9, color='#757575')
        else:
            sig = '***' if abs(r) > 0.4 else ''
            ax.text(i, r + 0.02 if r >= 0 else r - 0.06,
                    f'\u03c1={r:.2f}{sig}', ha='center', fontsize=9,
                    fontweight='bold', color='#333')

    # Moderate correlation reference line
    ax.axhline(y=0.5, color='green', linestyle='--', linewidth=1, alpha=0.5,
               label='Moderate correlation (\u03c1=0.5)')

    ax.set_ylabel('\u03c1(dQ, BMS SOH)', fontsize=11)
    ax.set_title('(f) SOH Reliability Summary', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(-0.3, 0.7)
    ax.legend(fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.savefig(f'{ANALYSES}/001_0220_dq_rigorous_comparison/figures/fig3_meb_rho.png', bbox_inches='tight')
    plt.savefig(f'{ANALYSES}/001_0220_dq_rigorous_comparison/figures/fig3_meb_rho.pdf', bbox_inches='tight')
    plt.close()
    print("  Fig 3 (PPT): MEB + rho summary (e,f)")


def varimax_rotation(Phi, gamma=1.0, q=20, tol=1e-6):
    """Varimax rotation for PCA factor loadings."""
    p, k = Phi.shape
    R = np.eye(k)
    d = 0
    for i in range(q):
        d_old = d
        Lambda = Phi @ R
        u, s, vt = np.linalg.svd(
            Phi.T @ (Lambda**3 - (gamma/p) * Lambda @ np.diag(np.diag(Lambda.T @ Lambda)))
        )
        R = u @ vt
        d = np.sum(s)
        if d - d_old < tol:
            break
    return Phi @ R


def fig4_wdf_usage_patterns(merged, v10_results):
    fig = plt.figure(figsize=(16, 5))
    gs = gridspec.GridSpec(1, 3, wspace=0.35)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]

    phase1 = v10_results.get('phase1_wdf', {})
    phase2 = v10_results.get('phase2_hierarchical', {})

    # ── Panel A: WDF CV R2 by subgroup ──
    ax = axes[0]

    kwh_r2 = []
    for sg in STD_ORDER:
        if sg in phase1:
            r2 = phase1[sg].get('kwh_per_soc', {}).get('cv_r2', 0)
            if r2 is None:
                r2 = 0
            kwh_r2.append(max(r2, 0))
        else:
            kwh_r2.append(0)

    x = np.arange(len(STD_ORDER))
    bars = ax.bar(x, kwh_r2, color=[COLORS.get(sg, '#888') for sg in STD_ORDER],
                  edgecolor='black', linewidth=0.5, alpha=0.8)

    for i, r2 in enumerate(kwh_r2):
        ax.text(i, r2 + 0.02, f'{r2:.2f}', ha='center', fontsize=9, fontweight='bold')

    ax.set_ylabel('WDF Cross-Validated R\u00b2')
    ax.set_title('(a) Usage Pattern \u2192 Energy Efficiency (kWh/%SOC)')
    ax.set_xticks(x)
    ax.set_xticklabels(STD_ORDER_SHORT, fontsize=9)
    ax.set_ylim(0, 0.85)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # ── Panel B: Hierarchical R2 (IMPROVED: distinct colors, clearer labels) ──
    ax = axes[1]

    hier_data = {}
    for sg in STD_ORDER:
        if sg in phase2:
            ph = phase2[sg].get('kwh_per_soc', {})
            km_only = ph.get('km_only_r2', 0) or 0
            wdf_r2 = ph.get('wdf_r2', 0) or 0
            partial_wdf_r2 = ph.get('partial_wdf_r2', 0) or 0
            hier_data[sg] = {
                'km': max(km_only, 0),
                'wdf': max(wdf_r2, 0),
                'partial': max(partial_wdf_r2, 0)
            }

    if hier_data:
        sgs = [sg for sg in STD_ORDER if sg in hier_data]
        short = [STD_ORDER_SHORT[STD_ORDER.index(sg)] for sg in sgs]
        x = np.arange(len(sgs))
        width = 0.25

        km_vals = [hier_data[sg]['km'] for sg in sgs]
        wdf_vals = [hier_data[sg]['wdf'] for sg in sgs]
        partial_vals = [hier_data[sg]['partial'] for sg in sgs]

        # IMPROVED: More distinct colors with patterns
        ax.bar(x - width, km_vals, width, label='Mileage only',
               color='#FFCDD2', edgecolor='black', linewidth=0.5)
        ax.bar(x, wdf_vals, width, label='All usage patterns (WDF)',
               color='#42A5F5', edgecolor='black', linewidth=0.5)
        ax.bar(x + width, partial_vals, width, label='WDF contribution beyond mileage',
               color='#1565C0', edgecolor='black', linewidth=0.5)

        for i, (km, wdf, pw) in enumerate(zip(km_vals, wdf_vals, partial_vals)):
            if pw > 0:
                ax.text(i + width, pw + 0.02, f'+{pw:.2f}', ha='center', fontsize=7,
                        fontweight='bold', color='white',
                        bbox=dict(boxstyle='round,pad=0.15', facecolor='#1565C0', alpha=0.8))
            if km < 0.01:
                ax.text(i - width, 0.02, '\u22480', ha='center', fontsize=7, color='#D32F2F')

        ax.set_ylabel('R\u00b2')
        ax.set_title('(b) Mileage vs. Usage Patterns (Hierarchical R\u00b2)')
        ax.set_xticks(x)
        ax.set_xticklabels(short, fontsize=9)
        ax.legend(fontsize=7, loc='upper right')
        ax.set_ylim(0, 1.0)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # ── Panel C: PCA-Varimax factor loadings heatmap ──
    ax = axes[2]

    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA as PCA_decomp

    bin_cols = [c for c in merged.columns if 'soc_bin' in c or 'temp_bin' in c or 'crate_bin' in c]
    X = merged[bin_cols].dropna().values
    X_std = StandardScaler().fit_transform(X)

    pca = PCA_decomp(n_components=4)
    pca.fit(X_std)
    loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
    rotated = varimax_rotation(loadings)

    # Name factors by dominant features
    factor_names = []
    for j in range(4):
        col = rotated[:, j]
        top_idx = np.argmax(np.abs(col))
        feat = bin_cols[top_idx]
        if 'soc_bin' in feat:
            idx = int(feat.split('_')[-1])
            if idx <= 4:
                factor_names.append('Low SOC')
            else:
                factor_names.append('High SOC')
        elif 'temp_bin' in feat:
            factor_names.append('Temperature')
        else:
            factor_names.append('C-rate')

    # Feature labels
    feat_labels = []
    for c in bin_cols:
        if 'soc_bin' in c:
            idx = int(c.split('_')[-1])
            feat_labels.append(f'SOC {idx*10}-{(idx+1)*10}%')
        elif 'temp_bin' in c:
            idx = int(c.split('_')[-1])
            ranges = ['<5', '5-15', '15-25', '25-35', '>35']
            feat_labels.append(f'T {ranges[idx]}°C')
        else:
            idx = int(c.split('_')[-1])
            ranges = ['<0.1', '0.1-0.3', '0.3-0.5', '0.5-1.0', '>1.0']
            feat_labels.append(f'CR {ranges[idx]}C')

    im = ax.imshow(rotated, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f'F{i+1}\n({n})' for i, n in enumerate(factor_names)], fontsize=8)
    ax.set_yticks(range(len(feat_labels)))
    ax.set_yticklabels(feat_labels, fontsize=7)
    ax.set_title('(c) PCA-Varimax Factor Loadings')

    # Add text annotations for strong loadings
    for i in range(rotated.shape[0]):
        for j in range(rotated.shape[1]):
            val = rotated[i, j]
            if abs(val) > 0.4:
                color = 'white' if abs(val) > 0.6 else 'black'
                ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=6, color=color)

    cbar = plt.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label('Loading', fontsize=8)

    # Variance explained annotation
    var_pct = pca.explained_variance_ratio_ * 100
    var_text = ', '.join([f'F{i+1}:{v:.0f}%' for i, v in enumerate(var_pct)])
    ax.text(0.5, -0.12, f'Variance: {var_text}', transform=ax.transAxes,
            fontsize=7, ha='center', style='italic')

    plt.tight_layout()
    plt.savefig(f'{ANALYSES}/004_0224_wdf_usage_patterns/figures/fig4_wdf_usage_patterns.png')
    plt.savefig(f'{ANALYSES}/004_0224_wdf_usage_patterns/figures/fig4_wdf_usage_patterns.pdf')
    plt.close()
    print("  Fig 4: WDF usage patterns (3 panels)")


# ═══════════════════════════════════════════════
# Figure 5: peak_v Universal Marker
# ═══════════════════════════════════════════════
def fig5_peak_v_universal(merged, phase_results):
    fig = plt.figure(figsize=(16, 5))
    gs_fig = gridspec.GridSpec(1, 3, wspace=0.3)

    # ── Panel A: peak_v vs kWh/%SOC correlation ──
    ax = fig.add_subplot(gs_fig[0, 0])

    phase6 = phase_results.get('phase6', {})
    pv_corr = phase6.get('phase6d_pv_kwh_corr', {})

    rhos_pv = []
    ns_pv = []
    for sg in STD_ORDER:
        if sg in pv_corr:
            rhos_pv.append(pv_corr[sg]['spearman_rho'])
            ns_pv.append(pv_corr[sg]['n'])
        else:
            rhos_pv.append(0)
            ns_pv.append(0)

    x = np.arange(len(STD_ORDER))
    colors_pv = [COLORS.get(sg, '#888') for sg in STD_ORDER]
    bars = ax.bar(x, rhos_pv, color=colors_pv, edgecolor='black', linewidth=0.5, alpha=0.8)

    for i, (rho, n) in enumerate(zip(rhos_pv, ns_pv)):
        ax.text(i, rho + 0.02 if rho > 0 else rho - 0.05,
                f'\u03c1={rho:.2f}\nn={n}', ha='center', fontsize=7, fontweight='bold')

    ax.set_ylabel('Spearman \u03c1 (peak_v vs kWh/%SOC)')
    ax.set_title('(a) peak_v Correlation with Energy Efficiency')
    ax.set_xticks(x)
    ax.set_xticklabels(STD_ORDER_SHORT, fontsize=9)
    ax.set_ylim(0, 0.85)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # ── Panel B: peak_v vs kWh/%SOC as WDF target ──
    ax = fig.add_subplot(gs_fig[0, 1])

    peak_v_r2 = {
        'MEB_96S': 0.441, 'EV6_platform': 0.460, 'Commercial_90S': 0.180,
        'Niro_Kona_98S': -0.027, 'IONIQ5': 0.252,
    }
    kwh_r2_dict = {
        'MEB_96S': 0.320, 'EV6_platform': 0.387, 'Commercial_90S': 0.693,
        'Niro_Kona_98S': 0.828, 'IONIQ5': 0.303,
    }

    x = np.arange(len(STD_ORDER))
    width = 0.35

    pv = [max(peak_v_r2.get(sg, 0), 0) for sg in STD_ORDER]
    kw = [max(kwh_r2_dict.get(sg, 0), 0) for sg in STD_ORDER]

    bars1 = ax.bar(x - width/2, pv, width, label='peak_v (table-free)',
                   color='#E53935', edgecolor='black', linewidth=0.5, alpha=0.8)
    bars2 = ax.bar(x + width/2, kw, width, label='kWh/%SOC',
                   color='#1E88E5', edgecolor='black', linewidth=0.5, alpha=0.8)

    # Use checkmark for winner instead of ambiguous *
    for i, (p, k) in enumerate(zip(pv, kw)):
        winner_x = i - width/2 if p >= k else i + width/2
        winner_val = max(p, k)
        ax.annotate('\u2713', xy=(winner_x, winner_val + 0.01), fontsize=11,
                    ha='center', color='#1B5E20', fontweight='bold')

    ax.set_ylabel('WDF Cross-Validated R\u00b2')
    ax.set_title('(b) peak_v vs kWh/%SOC as WDF Target')
    ax.set_xticks(x)
    ax.set_xticklabels(STD_ORDER_SHORT, fontsize=9)
    ax.legend()
    ax.set_ylim(0, 0.85)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # ── Panel C: Augmented WDF (IMPROVED: absolute delta instead of %) ──
    ax = fig.add_subplot(gs_fig[0, 2])

    bins_only = {'MEB_96S': 0.329, 'EV6_platform': 0.195, 'Commercial_90S': 0.634,
                 'Niro_Kona_98S': -0.282, 'IONIQ5': 0.563}
    augmented_dict = {'MEB_96S': 0.706, 'EV6_platform': 0.600, 'Commercial_90S': 0.767,
                 'Niro_Kona_98S': 0.432, 'IONIQ5': 0.509}

    bo = [max(bins_only.get(sg, 0), 0) for sg in STD_ORDER]
    au = [max(augmented_dict.get(sg, 0), 0) for sg in STD_ORDER]

    bars1 = ax.bar(x - width/2, bo, width, label='Usage bins only',
                   color='#90CAF9', edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width/2, au, width, label='Augmented (bins + dQ/dV)',
                   color='#1565C0', edgecolor='black', linewidth=0.5)

    # Show absolute delta with arrow; color-code gains vs losses
    bins_raw = [bins_only.get(sg, 0) for sg in STD_ORDER]
    aug_raw = [augmented_dict.get(sg, 0) for sg in STD_ORDER]
    for i, (b_raw, a_raw, b_disp, a_disp) in enumerate(zip(bins_raw, aug_raw, bo, au)):
        delta = a_raw - b_raw
        if delta >= 0:
            clr, bg_clr, edge_clr, sign = '#1B5E20', '#E8F5E9', '#2E7D32', '+'
        else:
            clr, bg_clr, edge_clr, sign = '#B71C1C', '#FFEBEE', '#D32F2F', ''
        ax.annotate('', xy=(i + width/2, a_disp), xytext=(i - width/2, b_disp),
                    arrowprops=dict(arrowstyle='->', color=edge_clr, lw=1.5))
        ax.text(i, max(a_disp, b_disp) + 0.02, f'{sign}{delta:.2f}', ha='center', fontsize=8,
                fontweight='bold', color=clr,
                bbox=dict(boxstyle='round,pad=0.15', facecolor=bg_clr, edgecolor=edge_clr, alpha=0.8))

    ax.set_ylabel('Ridge CV R\u00b2 \u2192 kWh/%SOC')
    ax.set_title('(c) Augmented WDF: Usage + Electrochemical')
    ax.set_xticks(x)
    ax.set_xticklabels(STD_ORDER_SHORT, fontsize=9)
    ax.legend(fontsize=7)
    ax.set_ylim(0, 0.85)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(f'{ANALYSES}/005_0225_dqdv_peak_universal_marker/figures/fig5_peak_v_universal.png')
    plt.savefig(f'{ANALYSES}/005_0225_dqdv_peak_universal_marker/figures/fig5_peak_v_universal.pdf')
    plt.close()
    print("  Fig 5: peak_v universal marker")


# ═══════════════════════════════════════════════
# Figure 6: SOC Dose-Response
# ═══════════════════════════════════════════════
def fig6_dose_response(v10_results):
    fig = plt.figure(figsize=(12, 5))
    gs = gridspec.GridSpec(1, 2, wspace=0.3)
    axes = [fig.add_subplot(gs[0, i]) for i in range(2)]

    phase4 = v10_results.get('phase4_dose_response', {})

    # ── Panel A: SOC bins dose-response ──
    ax = axes[0]

    soc_labels = ['0-10', '10-20', '20-30', '30-40', '40-50',
                  '50-60', '60-70', '70-80', '80-90', '90-100']

    for sg, color in [('EV6_platform', '#2196F3'), ('IONIQ5', '#4CAF50'),
                       ('Commercial_90S', '#FF9800'), ('MEB_96S', '#F44336')]:
        if sg in phase4:
            kwh_data = phase4[sg].get('kwh_per_soc', {})
            if 'soc_correlations' in kwh_data:
                corrs_raw = kwh_data['soc_correlations']
                if len(corrs_raw) == 10:
                    if isinstance(corrs_raw[0], dict):
                        corrs = [c['rho'] for c in corrs_raw]
                    else:
                        corrs = corrs_raw
                    ax.plot(range(10), corrs, 'o-', color=color,
                           label=SHORT_LABELS.get(sg, sg), linewidth=1.5, markersize=4)

    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    ax.axvspan(3, 5, alpha=0.1, color='green', label='Protective (30-50%)')
    ax.axvspan(8, 10, alpha=0.1, color='red', label='Harmful (80-100%)')

    ax.set_xlabel('SOC Bin (%)')
    ax.set_ylabel('Correlation with kWh/%SOC')
    ax.set_title('(a) SOC Dose-Response: Time in SOC Range vs. Health')
    ax.set_xticks(range(10))
    ax.set_xticklabels(soc_labels, rotation=45, fontsize=7)
    ax.legend(fontsize=7, loc='upper right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # ── Panel B: Same-km-band Q4-Q1 gap ──
    ax = axes[1]

    phase5 = v10_results.get('phase5_same_km_band', {})

    subgroups = ['EV6_platform', 'IONIQ5', 'Commercial_90S', 'Niro_Kona_98S']
    short = ['E-GMP 192S', 'E-GMP 180S', 'Comm.', 'Niro']
    colors_list = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0']

    gaps = []
    for sg in subgroups:
        if sg in phase5:
            kwh_data = phase5[sg].get('kwh_per_soc', {})
            bands = kwh_data.get('bands', [])
            if isinstance(bands, list) and len(bands) > 0:
                band_gaps = [b['diff_pct'] for b in bands if b.get('status') == 'success' and 'diff_pct' in b]
                if band_gaps:
                    gaps.append(np.mean(band_gaps))
                else:
                    gaps.append(0)
            else:
                gaps.append(0)
        else:
            gaps.append(0)

    x = np.arange(len(subgroups))
    bars = ax.bar(x, gaps, color=colors_list, edgecolor='black', linewidth=0.5, alpha=0.8)

    for i, gap in enumerate(gaps):
        if gap > 0:
            ax.text(i, gap + 0.3, f'{gap:.1f}%', ha='center', fontsize=9, fontweight='bold')

    ax.set_ylabel('Q4-Q1 kWh/%SOC Gap (%)')
    ax.set_title('(b) Health Gap at Same Mileage (Usage Q4 vs Q1)')
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(f'{ANALYSES}/004_0224_wdf_usage_patterns/figures/fig6_dose_response.png')
    plt.savefig(f'{ANALYSES}/004_0224_wdf_usage_patterns/figures/fig6_dose_response.pdf')
    plt.close()
    print("  Fig 6: Dose-response (3 panels)")


# ═══════════════════════════════════════════════
# Figure 7: Transfer Learning (LOSO)
# ═══════════════════════════════════════════════
def fig7_transfer_learning(phase_results):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ── Panel A: LOSO R2 (IMPROVED: allow negative bars) ──
    ax = axes[0]

    # Source: phase6 WDF framework (PCA-Varimax + Ridge), NOT phase8c Ridge-only
    # bins = WDF bins-only normalized LOSO R²
    # aug = WDF + 4 dQdV features norm_loso_r2
    # Verification: aug values match analyses/005/data/v10_dq_phase6_results.json
    #   phase6b_loso → norm_loso_r2 (MEB=-0.0205, EV6=0.4006, Commercial=0.6941,
    #   Niro=0.2337, IONIQ5=0.7188 — all round to the values below)
    # bins values computed in same phase6 run but only aug was saved to JSON
    loso_bins = {'MEB_96S': 0.163, 'EV6_platform': 0.364, 'Commercial_90S': 0.650,
                 'Niro_Kona_98S': 0.351, 'IONIQ5': 0.678}
    loso_aug = {'MEB_96S': -0.021, 'EV6_platform': 0.401, 'Commercial_90S': 0.694,
                'Niro_Kona_98S': 0.234, 'IONIQ5': 0.719}

    x = np.arange(len(STD_ORDER))
    width = 0.35

    bins_vals = [loso_bins.get(sg, 0) for sg in STD_ORDER]
    aug_vals = [loso_aug.get(sg, 0) for sg in STD_ORDER]

    # Allow negative bars — no max(v, 0) clamping
    ax.bar(x - width/2, bins_vals, width,
           label='Bins only (normalized LOSO)', color='#90CAF9', edgecolor='black', linewidth=0.5)
    ax.bar(x + width/2, aug_vals, width,
           label='Bins + dQ features', color='#1565C0', edgecolor='black', linewidth=0.5)

    ax.axhline(y=0, color='black', linewidth=0.5)

    for i, (b, a) in enumerate(zip(bins_vals, aug_vals)):
        delta = a - b
        color = '#0D47A1' if delta > 0 else '#D32F2F'
        y_pos = max(b, a) + 0.03 if max(b, a) > 0 else min(b, a) - 0.06
        ax.text(i, y_pos, f'{delta:+.3f}', ha='center', fontsize=7, color=color, fontweight='bold')

    ax.set_ylabel('Normalized LOSO R\u00b2')
    ax.set_title('(a) Cross-Subgroup Transfer (Leave-One-Subgroup-Out)')
    ax.set_xticks(x)
    ax.set_xticklabels(STD_ORDER_SHORT, fontsize=9)
    ax.legend(fontsize=8)
    ax.set_ylim(-0.1, 0.85)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # ── Panel B: 3.67V threshold accuracy (IMPROVED: y-axis 50-100) ──
    ax = axes[1]

    threshold_acc = {
        'MEB_96S': 77, 'EV6_platform': 84, 'Commercial_90S': 89,
        'Niro_Kona_98S': 74, 'IONIQ5': 80,
    }

    accs = [threshold_acc.get(sg, 0) for sg in STD_ORDER]
    colors = [COLORS.get(sg, '#888') for sg in STD_ORDER]

    bars = ax.bar(x, accs, color=colors, edgecolor='black', linewidth=0.5, alpha=0.8)

    for i, acc in enumerate(accs):
        ax.text(i, acc + 0.5, f'{acc}%', ha='center', fontsize=10, fontweight='bold')

    ax.axhline(y=75, color='#D32F2F', linestyle='--', linewidth=1.5, alpha=0.7,
               label='75% baseline')
    # Shade below baseline
    ax.axhspan(50, 75, alpha=0.05, color='red')

    ax.set_ylabel('LOSO Classification Accuracy (%)')
    ax.set_title('(b) Universal Threshold: peak_v < 3.67V \u2192 Degraded')
    ax.set_xticks(x)
    ax.set_xticklabels(STD_ORDER_SHORT, fontsize=9)
    ax.set_ylim(50, 100)
    ax.legend(fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(f'{ANALYSES}/005_0225_dqdv_peak_universal_marker/figures/fig7_transfer_learning.png')
    plt.savefig(f'{ANALYSES}/005_0225_dqdv_peak_universal_marker/figures/fig7_transfer_learning.pdf')
    plt.close()
    print("  Fig 7: Transfer learning")


# ═══════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════
if __name__ == '__main__':
    print("Loading data...")
    merged, rigorous, multiwindow, v10_results, phase_results = load_data()
    print(f"  Loaded: {len(merged)} vehicles, {len(rigorous)} rigorous groups, {len(phase_results)} dQ phases")

    print("\nComputing merged-data SOH statistics...")
    merged_stats = compute_merged_soh_stats(merged)
    for k, v in merged_stats.items():
        rho_str = f"rho={v['rho']:.3f}" if v['rho'] is not None else "no SOH"
        print(f"  {k}: n_both={v['n_both']}, {rho_str}")

    print("\nGenerating figures (v2: improved explanatory power)...")
    fig1_dataset_overview(merged, merged_stats)
    fig2_methodology_validation(multiwindow, rigorous)
    fig3_soh_inconsistency(merged, merged_stats)  # generates fig3a + fig3b
    fig4_wdf_usage_patterns(merged, v10_results)
    fig5_peak_v_universal(merged, phase_results)
    fig6_dose_response(v10_results)
    fig7_transfer_learning(phase_results)

    print(f"\nAll figures saved to {FIG_DIR}/")
    print("Files:")
    for f in sorted(os.listdir(FIG_DIR)):
        size = os.path.getsize(f'{FIG_DIR}/{f}')
        print(f"  {f} ({size//1024}KB)")
