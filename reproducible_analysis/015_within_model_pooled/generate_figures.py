#!/usr/bin/env python3
"""
015: Figure generation for Fig 4 and Fig 7 (within-model pooled methodology).
Reads results from 015/data/results.json.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import os
import warnings
warnings.filterwarnings('ignore')

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.path.dirname(os.path.dirname(BASE))
DATA_000 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), data)
FIG_DIR = os.path.join(BASE, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

COLORS = {
    'EV6_platform': '#2196F3',
    'IONIQ5': '#4CAF50',
    'Commercial_90S': '#FF9800',
    'Niro_Kona_98S': '#9C27B0',
    'MEB_96S': '#F44336',
}
STD_ORDER = ['EV6_platform', 'IONIQ5', 'Commercial_90S', 'Niro_Kona_98S', 'MEB_96S']
STD_ORDER_SHORT = ['E-GMP 192S', 'E-GMP 180S', 'Comm.', 'Niro', 'MEB']


def varimax_rotation(Phi, gamma=1.0, q=20, tol=1e-6):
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


def fig4_wdf_usage_patterns(merged, results):
    """Fig 4: WDF Usage Patterns (within-model pooled PCA-5)."""
    fig = plt.figure(figsize=(16, 5))
    gs = gridspec.GridSpec(1, 3, wspace=0.35)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    
    panel_a = results['fig4']['panel_a']
    panel_b = results['fig4']['panel_b']
    
    # ── Panel A: bins→kWh R² ──
    ax = axes[0]
    kwh_r2 = []
    for sg in STD_ORDER:
        if sg in panel_a:
            r2 = panel_a[sg]['pooled_r2']
            kwh_r2.append(max(r2, 0) if r2 is not None else 0)
        else:
            kwh_r2.append(0)
    
    x = np.arange(len(STD_ORDER))
    bars = ax.bar(x, kwh_r2, color=[COLORS.get(sg, '#888') for sg in STD_ORDER],
                  edgecolor='black', linewidth=0.5, alpha=0.8)
    
    for i, r2 in enumerate(kwh_r2):
        ax.text(i, r2 + 0.02, f'{r2:.2f}', ha='center', fontsize=9, fontweight='bold')
    
    ax.set_ylabel('Within-Model Pooled CV R\u00b2')
    ax.set_title('(a) Usage Pattern \u2192 Energy Efficiency (kWh/%SOC)')
    ax.set_xticks(x)
    ax.set_xticklabels(STD_ORDER_SHORT, fontsize=9)
    ax.set_ylim(0, 1.0)
    
    # ── Panel B: Hierarchical R² ──
    ax = axes[1]
    
    sgs = [sg for sg in STD_ORDER if sg in panel_b]
    short = [STD_ORDER_SHORT[STD_ORDER.index(sg)] for sg in sgs]
    x = np.arange(len(sgs))
    width = 0.25
    
    km_vals = [max(panel_b[sg]['km_only'], 0) for sg in sgs]
    wdf_vals = [max(panel_b[sg]['wdf'], 0) for sg in sgs]
    partial_vals = [max(panel_b[sg]['partial_wdf'], 0) for sg in sgs]
    
    ax.bar(x - width, km_vals, width, label='Mileage only',
           color='#FFCDD2', edgecolor='black', linewidth=0.5)
    ax.bar(x, wdf_vals, width, label='All usage patterns (WDF)',
           color='#42A5F5', edgecolor='black', linewidth=0.5)
    ax.bar(x + width, partial_vals, width, label='WDF beyond mileage',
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
    
    # ── Panel C: PCA-Varimax factor loadings (same as before) ──
    ax = axes[2]
    
    bin_cols = [c for c in merged.columns if 'soc_bin' in c or 'temp_bin' in c or 'crate_bin' in c]
    X = merged[bin_cols].dropna().values
    X_std = StandardScaler().fit_transform(X)
    
    pca = PCA(n_components=4)
    pca.fit(X_std)
    loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
    rotated = varimax_rotation(loadings)
    
    factor_names = []
    for j in range(4):
        col = rotated[:, j]
        top_idx = np.argmax(np.abs(col))
        feat = bin_cols[top_idx]
        if 'soc_bin' in feat:
            idx = int(feat.split('_')[-1])
            factor_names.append('Low SOC' if idx <= 4 else 'High SOC')
        elif 'temp_bin' in feat:
            factor_names.append('Temperature')
        else:
            factor_names.append('C-rate')
    
    feat_labels = []
    for c in bin_cols:
        if 'soc_bin' in c:
            idx = int(c.split('_')[-1])
            feat_labels.append(f'SOC {idx*10}-{(idx+1)*10}%')
        elif 'temp_bin' in c:
            idx = int(c.split('_')[-1])
            ranges = ['<5', '5-15', '15-25', '25-35', '>35']
            feat_labels.append(f'T {ranges[idx]}\u00b0C')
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
    
    for i in range(rotated.shape[0]):
        for j in range(rotated.shape[1]):
            val = rotated[i, j]
            if abs(val) > 0.4:
                color = 'white' if abs(val) > 0.6 else 'black'
                ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=6, color=color)
    
    cbar = plt.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label('Loading', fontsize=8)
    
    var_pct = pca.explained_variance_ratio_ * 100
    var_text = ', '.join([f'F{i+1}:{v:.0f}%' for i, v in enumerate(var_pct)])
    ax.text(0.5, -0.12, f'Variance: {var_text}', transform=ax.transAxes,
            fontsize=7, ha='center', style='italic')
    
    plt.tight_layout()
    plt.savefig(f'{FIG_DIR}/fig4_wdf_usage_patterns.png', dpi=150)
    plt.savefig(f'{FIG_DIR}/fig4_wdf_usage_patterns.pdf')
    plt.close()
    print("  Fig 4: WDF usage patterns (3 panels)")


def fig5_peak_v_universal(results):
    """Fig 7 in paper: peak_v Universal Marker (within-model pooled)."""
    fig = plt.figure(figsize=(16, 5))
    gs_fig = gridspec.GridSpec(1, 3, wspace=0.3)
    
    panel_a = results['fig7']['panel_a']
    panel_b = results['fig7']['panel_b']
    panel_c = results['fig7']['panel_c']
    
    # ── Panel A: peak_v ↔ kWh pooled ρ ──
    ax = fig.add_subplot(gs_fig[0, 0])
    
    rhos = []
    ns = []
    for sg in STD_ORDER:
        if sg in panel_a:
            rhos.append(panel_a[sg]['pooled_rho'])
            ns.append(panel_a[sg]['n'])
        else:
            rhos.append(0)
            ns.append(0)
    
    x = np.arange(len(STD_ORDER))
    colors = [COLORS.get(sg, '#888') for sg in STD_ORDER]
    bars = ax.bar(x, rhos, color=colors, edgecolor='black', linewidth=0.5, alpha=0.8)
    
    for i, (rho, n) in enumerate(zip(rhos, ns)):
        sig = '***' if panel_a.get(STD_ORDER[i], {}).get('pooled_p', 1) < 0.001 else ''
        ax.text(i, rho + 0.02, f'\u03c1={rho:.2f}{sig}\nn={n}',
                ha='center', fontsize=7, fontweight='bold')
    
    ax.set_ylabel('Within-Model Pooled Spearman \u03c1')
    ax.set_title('(a) peak_v \u2194 Energy Efficiency (kWh/%SOC)')
    ax.set_xticks(x)
    ax.set_xticklabels(STD_ORDER_SHORT, fontsize=9)
    ax.set_ylim(0, 0.85)
    
    # ── Panel B: bins→peak_v vs bins→kWh R² ──
    ax = fig.add_subplot(gs_fig[0, 1])
    
    pv_r2 = []
    kw_r2 = []
    for sg in STD_ORDER:
        if sg in panel_b:
            pv = panel_b[sg]['bins_to_peak_v']['pooled_r2']
            kw = panel_b[sg]['bins_to_kwh']['pooled_r2']
            pv_r2.append(max(pv, 0) if pv is not None else 0)
            kw_r2.append(max(kw, 0) if kw is not None else 0)
        else:
            pv_r2.append(0)
            kw_r2.append(0)
    
    x = np.arange(len(STD_ORDER))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, pv_r2, width, label='peak_v (table-free)',
                   color='#E53935', edgecolor='black', linewidth=0.5, alpha=0.8)
    bars2 = ax.bar(x + width/2, kw_r2, width, label='kWh/%SOC',
                   color='#1E88E5', edgecolor='black', linewidth=0.5, alpha=0.8)
    
    for i, (p, k) in enumerate(zip(pv_r2, kw_r2)):
        winner_x = i - width/2 if p >= k else i + width/2
        winner_val = max(p, k)
        ax.annotate('\u2713', xy=(winner_x, winner_val + 0.01), fontsize=11,
                    ha='center', color='#1B5E20', fontweight='bold')
    
    ax.set_ylabel('Within-Model Pooled CV R\u00b2')
    ax.set_title('(b) WDF Target Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(STD_ORDER_SHORT, fontsize=9)
    ax.legend(fontsize=8)
    ax.set_ylim(0, 0.85)
    
    # ── Panel C: Augmented WDF (bins only vs bins + peak_v) ──
    ax = fig.add_subplot(gs_fig[0, 2])
    
    bo_vals = []
    au_vals = []
    deltas = []
    for sg in STD_ORDER:
        if sg in panel_c:
            bo = panel_c[sg]['bins_only_r2']
            au = panel_c[sg]['augmented_r2']
            bo_vals.append(max(bo, 0))
            au_vals.append(max(au, 0))
            deltas.append(au - bo)
        else:
            bo_vals.append(0)
            au_vals.append(0)
            deltas.append(0)
    
    x = np.arange(len(STD_ORDER))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, bo_vals, width, label='Usage bins only',
                   color='#90CAF9', edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width/2, au_vals, width, label='Augmented (bins + peak_v)',
                   color='#1565C0', edgecolor='black', linewidth=0.5)
    
    for i, (b, a, d) in enumerate(zip(bo_vals, au_vals, deltas)):
        if d >= 0:
            clr, bg, edge, sign = '#1B5E20', '#E8F5E9', '#2E7D32', '+'
        else:
            clr, bg, edge, sign = '#B71C1C', '#FFEBEE', '#D32F2F', ''
        ax.annotate('', xy=(i + width/2, a), xytext=(i - width/2, b),
                    arrowprops=dict(arrowstyle='->', color=edge, lw=1.5))
        y_pos = max(a, b) + 0.02
        ax.text(i, y_pos, f'{sign}{d:.3f}', ha='center', fontsize=8,
                fontweight='bold', color=clr,
                bbox=dict(boxstyle='round,pad=0.15', facecolor=bg, edgecolor=edge, alpha=0.8))
    
    ax.set_ylabel('Within-Model Pooled CV R\u00b2 \u2192 kWh/%SOC')
    ax.set_title('(c) Augmented WDF: Usage + peak_v')
    ax.set_xticks(x)
    ax.set_xticklabels(STD_ORDER_SHORT, fontsize=9)
    ax.legend(fontsize=7)
    ax.set_ylim(0, 0.85)
    
    plt.tight_layout()
    plt.savefig(f'{FIG_DIR}/fig5_peak_v_universal.pdf')
    plt.savefig(f'{FIG_DIR}/fig5_peak_v_universal.png', dpi=150)
    plt.close()
    print("  Fig 5 (paper Fig 7): peak_v universal marker")


if __name__ == '__main__':
    with open(os.path.join(BASE, 'data', 'results.json')) as f:
        results = json.load(f)
    
    merged = pd.read_csv(os.path.join(DATA_000, 'battery_epidemiology_anonymized.csv'))
    
    print("Generating figures (015: within-model pooled)...")
    fig4_wdf_usage_patterns(merged, results)
    fig5_peak_v_universal(results)
    
    print(f"\nFigures saved to {FIG_DIR}/")
    for f in sorted(os.listdir(FIG_DIR)):
        size = os.path.getsize(os.path.join(FIG_DIR, f))
        print(f"  {f} ({size//1024}KB)")
