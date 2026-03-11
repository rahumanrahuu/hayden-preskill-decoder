"""
hp_visualization.py  (v2 — 7 figures)
======================================
All Hayden-Preskill figures saved to results/images/.

Figures:
  1. hayden_preskill_page_curve.png
  2. message_fidelity.png            (existing)
  3. entropy_balance.png             (existing)
  4. radiation_information.png       (existing)
  5. decoder_fidelity.png            ← NEW: all 3 decoders vs emission
  6. radiation_correlation_matrix.png← NEW: Z-Z heatmap at final step
  7. information_flow.png            ← NEW: MI + signal strength over time
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import os

from hp_experiment import HPResult

STYLE = {
    'figure.facecolor' : '#07090f',
    'axes.facecolor'   : '#0d1117',
    'axes.edgecolor'   : '#1c2333',
    'axes.labelcolor'  : '#c9d1e0',
    'axes.titlecolor'  : '#e6edff',
    'xtick.color'      : '#5a6a8a',
    'ytick.color'      : '#5a6a8a',
    'grid.color'       : '#161d2c',
    'grid.linestyle'   : '--',
    'grid.linewidth'   : 0.5,
    'text.color'       : '#c9d1e0',
    'legend.facecolor' : '#111827',
    'legend.edgecolor' : '#1c2333',
    'lines.linewidth'  : 2.2,
    'font.family'      : 'DejaVu Sans',
    'savefig.facecolor': '#07090f',
}

C_MSG   = '#ff6b8e'
C_INT   = '#ffb347'
C_BOB   = '#00f5c4'
C_PETZ  = '#57cbff'
C_INV   = '#c792ea'
C_SVD   = '#a8ff78'
C_MI    = '#ffd93d'
C_MARK  = '#ff4757'
C_THRESH= '#ffd93d'

SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'results', 'images')


def _save(fig, name):
    os.makedirs(SAVE_DIR, exist_ok=True)
    path = os.path.join(SAVE_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {path}")
    return path


def _ax_base(ax, title='', xlabel='', ylabel=''):
    ax.set_title(title, fontsize=12, fontweight='bold', pad=8)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=8)


def _add_recovery_vline(ax, result, ymax=1.05):
    rs = result.recovery_step
    if rs is not None:
        ax.axvline(rs, color=C_MARK, lw=1.3, linestyle='--', alpha=0.8,
                   label=f'Recovery k={rs}')


# ---------------------------------------------------------------------------
# Figure 1 — Page Curve
# ---------------------------------------------------------------------------

def plot_page_curve(result: HPResult, save=True):
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(10, 4.5),
                           facecolor=STYLE['figure.facecolor'])
    ax.set_facecolor(STYLE['axes.facecolor'])
    snaps = result.snapshots
    k  = [s.emit_step  for s in snaps]
    SA = [s.S_message  for s in snaps]
    SB = [s.S_interior for s in snaps]
    SC = [s.S_bob      for s in snaps]
    ax.plot(k, SA, color=C_MSG, lw=2.3, label='S(message)  A')
    ax.plot(k, SB, color=C_INT, lw=2.3, linestyle='--', label='S(interior)  B_rest')
    ax.plot(k, SC, color=C_BOB, lw=2.3, linestyle='-.', label='S(Bob = C + D_k)')
    ax.fill_between(k, SC, alpha=0.1, color=C_BOB)
    _add_recovery_vline(ax, result)
    ax.legend(fontsize=8, framealpha=0.7)
    _ax_base(ax,
             title  = 'Entropy Evolution — Page Curve (HP Protocol)',
             xlabel = 'Interior qubits revealed to Bob  k',
             ylabel = 'Von Neumann Entropy (bits)')
    plt.tight_layout()
    if save: _save(fig, 'hayden_preskill_page_curve.png')
    return fig


# ---------------------------------------------------------------------------
# Figure 2 — Decoder Fidelity Comparison  (NEW)
# ---------------------------------------------------------------------------

def plot_decoder_fidelity(result: HPResult, save=True):
    """All three decoders on same axes — core HP recovery plot."""
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(10, 5),
                           facecolor=STYLE['figure.facecolor'])
    ax.set_facecolor(STYLE['axes.facecolor'])
    snaps = result.snapshots
    k      = [s.emit_step      for s in snaps]
    F_petz = [s.fidelity_petz  for s in snaps]
    F_inv  = [s.fidelity_inv   for s in snaps]
    F_svd  = [s.fidelity_svd   for s in snaps]
    F_best = [s.fidelity_best  for s in snaps]

    ax.plot(k, F_petz, color=C_PETZ, lw=2.5,
            label='Petz Recovery Map  (optimal quantum channel)')
    ax.plot(k, F_inv,  color=C_INV,  lw=2.5, linestyle='--',
            label='Scramble-Inverse  U_HP†  (Yoshida–Kitaev)')
    ax.plot(k, F_svd,  color=C_SVD,  lw=2.0, linestyle='-.',
            label='SVD Correlation Reconstruction')
    ax.fill_between(k, F_best, alpha=0.08, color='white',
                    label='Best decoder envelope')

    # Threshold
    ax.axhline(0.75, color=C_THRESH, lw=1.5, linestyle=':',
               label='Recovery threshold  F = 0.75')
    ax.axhline(1/2**result.cfg.n_msg, color='#3a4560', lw=1.0,
               linestyle=':', alpha=0.7,
               label=f'Random  1/{2**result.cfg.n_msg}')

    # Shade success
    F_arr = np.array(F_best)
    k_arr = np.array(k)
    ax.fill_between(k_arr, 0.75, F_arr,
                    where=(F_arr >= 0.75), alpha=0.15, color=C_THRESH)

    _add_recovery_vline(ax, result)
    # HP prediction line
    n_msg = result.cfg.n_msg
    ax.axvline(n_msg, color='white', lw=0.8, linestyle='--', alpha=0.4,
               label=f'HP prediction  k ≈ {n_msg}')

    ax.set_ylim(-0.05, 1.08)
    ax.set_xlim(-0.2, result.cfg.n_interior + 0.2)
    ax.legend(fontsize=8, framealpha=0.75, loc='upper left')
    _ax_base(ax,
             title  = 'Decoder Fidelity Comparison  F = ⟨ψ|ρ_decoded|ψ⟩',
             xlabel = 'Interior qubits revealed to Bob  k',
             ylabel = 'Recovery Fidelity  F')

    # Annotate recovery if found
    rs = result.recovery_step
    if rs is not None:
        ax.annotate(f'★ Recovery\nk = {rs}',
                    xy=(rs, F_best[rs]), xytext=(rs+0.3, F_best[rs]-0.15),
                    color=C_MARK, fontsize=9, fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color=C_MARK, lw=1.5))

    plt.tight_layout()
    if save: _save(fig, 'decoder_fidelity.png')
    return fig


# ---------------------------------------------------------------------------
# Figure 3 — Radiation Correlation Matrix Heatmap  (NEW)
# ---------------------------------------------------------------------------

def plot_radiation_correlation(result: HPResult, save=True):
    """Z-Z Pauli correlator heatmap of Bob's radiation at final step."""
    plt.rcParams.update(STYLE)

    # Use the last step with at least 2 Bob qubits
    history = [h for h in result.recon_history if h['n_bob'] >= 2]
    if not history:
        print("  (skipping correlation heatmap — not enough data)")
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12, 5),
                             facecolor=STYLE['figure.facecolor'])

    cmap = plt.cm.RdBu_r

    for idx, (step_idx, ax) in enumerate(zip([0, -1], axes)):
        h = history[min(step_idx, len(history)-1)]
        C = h['corr_matrix']
        n = C.shape[0]
        im = ax.imshow(C, cmap=cmap, vmin=-1, vmax=1,
                       aspect='auto', interpolation='nearest')
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels([f'B{i}' for i in range(n)], fontsize=8)
        ax.set_yticklabels([f'B{i}' for i in range(n)], fontsize=8)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f'{C[i,j]:.2f}', ha='center', va='center',
                        fontsize=7, color='white' if abs(C[i,j]) > 0.5 else '#c9d1e0')
        ax.set_title(
            f"Z-Z Correlators  |Bob| = {h['n_bob']} qubits  "
            f"(emit k={h['emit_step']})",
            fontsize=10, fontweight='bold', color='#e6edff')
        ax.set_facecolor(STYLE['axes.facecolor'])
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Radiation Qubit Z–Z Correlation Matrices\n"
                 "(Bob's register: early vs late emission)",
                 fontsize=12, fontweight='bold', color='#e6edff')
    plt.tight_layout()
    if save: _save(fig, 'radiation_correlation_matrix.png')
    return fig


# ---------------------------------------------------------------------------
# Figure 4 — Information Flow  (NEW)
# ---------------------------------------------------------------------------

def plot_information_flow(result: HPResult, save=True):
    """Mutual information + signal strength + fidelity in one dashboard."""
    plt.rcParams.update(STYLE)
    fig = plt.figure(figsize=(13, 5), facecolor=STYLE['figure.facecolor'])
    gs  = GridSpec(1, 3, figure=fig, wspace=0.35)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])
    for ax in [ax1, ax2, ax3]:
        ax.set_facecolor(STYLE['axes.facecolor'])

    snaps = result.snapshots
    k  = [s.emit_step   for s in snaps]
    MI = [s.MI_msg_bob  for s in snaps]

    # Panel 1: Mutual information
    ax1.plot(k, MI, color=C_MI, lw=2.5, label='I(A : Bob)')
    ax1.fill_between(k, MI, alpha=0.15, color=C_MI)
    ax1.axhline(result.cfg.n_msg, color=C_MSG, lw=1.2, linestyle='--',
                alpha=0.7, label=f'Max = n_msg = {result.cfg.n_msg}')
    ax1.set_ylim(-0.1, result.cfg.n_msg * 1.3)
    _add_recovery_vline(ax1, result)
    ax1.legend(fontsize=8, framealpha=0.7)
    _ax_base(ax1, title='Mutual Information',
             xlabel='k (B qubits revealed)', ylabel='I(A:Bob) bits')

    # Panel 2: SVD signal strength
    sigs = [h.get('signal_strength', 0) for h in result.recon_history]
    ranks= [h.get('rank_effective',  0) for h in result.recon_history]
    ks   = [h['emit_step'] for h in result.recon_history]
    ax2.plot(ks, sigs,  color=C_SVD, lw=2.3, label='signal / noise ratio')
    ax2.fill_between(ks, sigs, alpha=0.12, color=C_SVD)
    ax2_r = ax2.twinx()
    ax2_r.plot(ks, ranks, color=C_INT, lw=1.5, linestyle='--',
               alpha=0.7, label='Effective rank')
    ax2_r.set_ylabel('SVD effective rank', color=C_INT, fontsize=8)
    ax2_r.tick_params(colors=C_INT, labelsize=7)
    ax2.legend(fontsize=8, framealpha=0.7, loc='upper left')
    _ax_base(ax2, title='SVD Signal Strength',
             xlabel='k (B qubits revealed)', ylabel='Signal / Noise')

    # Panel 3: All fidelities stacked
    F_p = [s.fidelity_petz for s in snaps]
    F_i = [s.fidelity_inv  for s in snaps]
    F_s = [s.fidelity_svd  for s in snaps]
    ax3.fill_between(k, F_p, alpha=0.25, color=C_PETZ)
    ax3.fill_between(k, F_i, alpha=0.20, color=C_INV)
    ax3.fill_between(k, F_s, alpha=0.15, color=C_SVD)
    ax3.plot(k, F_p, color=C_PETZ, lw=2.0, label='Petz')
    ax3.plot(k, F_i, color=C_INV,  lw=2.0, linestyle='--', label='U_HP†')
    ax3.plot(k, F_s, color=C_SVD,  lw=1.5, linestyle='-.', label='SVD')
    ax3.axhline(0.75, color=C_THRESH, lw=1.2, linestyle=':', alpha=0.8)
    ax3.set_ylim(-0.05, 1.1)
    ax3.legend(fontsize=8, framealpha=0.7)
    _ax_base(ax3, title='Decoder Fidelities Overlay',
             xlabel='k (B qubits revealed)', ylabel='Fidelity F')

    fig.suptitle('Information Flow: Alice → BH → Hawking Radiation → Bob',
                 fontsize=12, fontweight='bold', color='#e6edff', y=1.02)
    plt.tight_layout()
    if save: _save(fig, 'information_flow.png')
    return fig


# ---------------------------------------------------------------------------
# Figures 5,6 — existing plots (entropy balance, radiation info)
# ---------------------------------------------------------------------------

def plot_entropy_balance(result: HPResult, save=True):
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(10, 4.5),
                           facecolor=STYLE['figure.facecolor'])
    ax.set_facecolor(STYLE['axes.facecolor'])
    snaps = result.snapshots
    k  = np.array([s.emit_step  for s in snaps])
    SB = np.array([s.S_interior for s in snaps])
    SC = np.array([s.S_bob      for s in snaps])
    ax.stackplot(k, [SB, SC],
                 labels=['S(interior remaining)', 'S(Bob radiation)'],
                 colors=[C_INT, C_BOB], alpha=0.65)
    ax.plot(k, [s.S_message for s in snaps], color=C_MSG, lw=2.3,
            linestyle='--', label='S(message)', zorder=5)
    _add_recovery_vline(ax, result)
    ax.legend(fontsize=8, framealpha=0.7)
    _ax_base(ax, title='Entropy Balance During Emission',
             xlabel='k',  ylabel='Entropy (bits)')
    plt.tight_layout()
    if save: _save(fig, 'entropy_balance.png')
    return fig


def plot_radiation_information(result: HPResult, save=True):
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5),
                             facecolor=STYLE['figure.facecolor'])
    ax_n, ax_f = axes
    for ax in axes: ax.set_facecolor(STYLE['axes.facecolor'])
    snaps = result.snapshots
    k  = [s.emit_step     for s in snaps]
    nb = [s.n_bob_qubits  for s in snaps]
    Fb = [s.fidelity_best for s in snaps]
    ax_n.fill_between(k, nb, alpha=0.25, color=C_BOB)
    ax_n.plot(k, nb, color=C_BOB, lw=2.0, label="Bob's total qubits")
    ax_n.axhline(result.cfg.n_bob_ref, color=C_INT, lw=1.2, linestyle='--',
                 alpha=0.7, label=f"|C|={result.cfg.n_bob_ref}")
    ax_n.legend(fontsize=8); ax_n.grid(True, alpha=0.3)
    _ax_base(ax_n, title="Bob's Register Growth",
             xlabel='k', ylabel='Qubits')
    ax_f.plot(nb, Fb, color=C_PETZ, lw=2.3, marker='o', ms=5,
              label='Best decoder fidelity')
    ax_f.axhline(0.75, color=C_THRESH, lw=1.3, linestyle='--',
                 label='Threshold 0.75')
    ax_f.set_ylim(-0.05, 1.1)
    ax_f.legend(fontsize=8); ax_f.grid(True, alpha=0.3)
    _ax_base(ax_f, title='Recovery vs Bob Qubit Count',
             xlabel="Bob's qubits", ylabel='Fidelity')
    plt.tight_layout()
    if save: _save(fig, 'radiation_information.png')
    return fig


# ---------------------------------------------------------------------------
# Master
# ---------------------------------------------------------------------------

def plot_all(result: HPResult, save=True, show=True):
    """Generate all 7 figures."""
    print("\n  Generating Hayden–Preskill plots ...")
    plot_page_curve(result,                  save=save)
    plot_decoder_fidelity(result,            save=save)
    plot_entropy_balance(result,             save=save)
    plot_radiation_information(result,       save=save)
    plot_information_flow(result,            save=save)
    plot_radiation_correlation(result,       save=save)
    if show:
        plt.show()
    plt.close('all')
    print("  All plots saved.")
