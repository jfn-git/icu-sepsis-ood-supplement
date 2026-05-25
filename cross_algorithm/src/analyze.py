"""Analyze all 14 method variants and produce paper outputs.

Outputs in results/:
  Table 1 — e1_main_table.{csv,md}
  Figure 1 — e2_learning_curves.png (headline) + e2_learning_curves_all.png
  Table 2 — e3_mask_ablation.{csv,md}
  Table 3 — e4_mbrl_ablation.{csv,md}
  Table 4 — e5_ppo_prior_ablation.{csv,md}
  Figure 2 — e6_sofa_bars.png + e6_sofa_table.{csv,md}
  Inline   — e7_inadm_diag.{csv,md}

Usage:
    python analyze.py            # produce everything
    python analyze.py --only e1  # one experiment only
"""
from __future__ import annotations
import argparse
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
from scipy import stats as scistats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import (NS, NA, value_iteration, get_dynamics,
                    RAW_DIR, SUMMARY_DIR, FIG_DIR)

SOURCES = {
    'aa_tabular.csv':        ['QLearning', 'AA_QLearning', 'Sarsa', 'AA_Sarsa'],
    'aa_mbrl.csv':           ['AA_MBRL_greedy'],
    'aa_mbrl_extra.csv':     ['AA_MBRL_Shaped', 'AA_MBRL_KL', 'AA_MBRL_Full'],
    'cleanrl_ppo.csv':       ['PPO_T', 'AA_PPO_T'],
    'cleanrl_dqn.csv':       ['DQN_T', 'AA_DQN_T'],
    'cleanrl_ppo_shaped.csv':['AA_PPO_Shaped'],
    'cleanrl_ppo_kl.csv':    ['AA_PPO_KL'],
    'cleanrl_ppo_full.csv':  ['AA_PPO_Full'],
}

PRETTY = {
    'QLearning':       'Q-Learning',
    'Sarsa':           'Sarsa',
    'PPO_T':           'PPO (tabular)',
    'DQN_T':           'DQN (tabular)',
    'AA_QLearning':    'AA-Q-Learning',
    'AA_Sarsa':        'AA-Sarsa',
    'AA_PPO_T':        'AA-PPO',
    'AA_DQN_T':        'AA-DQN',
    'AA_MBRL_greedy':  'AA-MBRL',
    'AA_MBRL_Shaped':  'AA-MBRL-Shaped',
    'AA_MBRL_KL':      'AA-MBRL-KL',
    'AA_MBRL_Full':    'AA-MBRL-Full',
    'AA_PPO_Shaped':   'AA-PPO-Shaped',
    'AA_PPO_KL':       'AA-PPO-KL',
    'AA_PPO_Full':     'AA-PPO-Full',
}

GROUPING = [
    ('Baselines', ['Sarsa', 'QLearning', 'PPO_T', 'DQN_T']),
    ('C1 — Admissibility mask', ['AA_Sarsa', 'AA_QLearning', 'AA_PPO_T', 'AA_DQN_T']),
    ('C2 — Model-based + mask', ['AA_MBRL_greedy']),
    ('C3 — AA-MBRL + extra priors', ['AA_MBRL_Shaped', 'AA_MBRL_KL', 'AA_MBRL_Full']),
    ('C3 — AA-PPO + extra priors',  ['AA_PPO_Shaped', 'AA_PPO_KL', 'AA_PPO_Full']),
]


# -----------------------------
# Loading
# -----------------------------
def load_all() -> pd.DataFrame:
    frames = []
    for fname in SOURCES:
        p = RAW_DIR / fname
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df = df[df['algo'] != 'algo'].copy()
        for c in ['seed', 'episodes', 'steps', 'train_return_smooth',
                  'eval_return', 'eval_se', 'eval_ep_len', 'inadm_rate', 'wall_s']:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors='coerce')
        df = df.dropna(subset=['eval_return', 'episodes', 'seed'])
        frames.append(df)
    if not frames:
        raise SystemExit('No CSVs found.')
    return pd.concat(frames, ignore_index=True)


# -----------------------------
# References (exact)
# -----------------------------
def compute_references(dyn) -> dict:
    tx = dyn['tx_mat']; r = dyn['r_mat']
    pi_opt, V_opt, _ = value_iteration(tx, r, gamma=1.0)
    pi_rand = np.full((NS, NA), 1.0 / NA)
    pi_exp = np.asarray(dyn['expert_policy'], dtype=np.float64)
    pi_exp = pi_exp / np.maximum(pi_exp.sum(axis=1, keepdims=True), 1e-12)

    def _V(pi_mat):
        R_sa = (tx * r).sum(axis=2)
        R_pi = (pi_mat * R_sa).sum(axis=1)
        P_pi = (pi_mat[..., None] * tx).sum(axis=1)
        V = np.zeros(NS)
        for _ in range(5000):
            V_new = R_pi + P_pi @ V
            if np.max(np.abs(V_new - V)) < 1e-10:
                V = V_new; break
            V = V_new
        return V

    def _det(arr):
        m = np.zeros((NS, NA)); m[np.arange(NS), arr] = 1.0; return m

    d0 = np.asarray(dyn['d0'], dtype=np.float64)
    return dict(
        random=float(d0 @ _V(pi_rand)),
        expert=float(d0 @ _V(pi_exp)),
        optimal=float(d0 @ _V(_det(pi_opt))),
        pi_opt=pi_opt, pi_expert=pi_exp, pi_random=pi_rand,
        tx=tx, r=r, d0=d0,
    )


# -----------------------------
# Convergence point (paper criterion)
# -----------------------------
def find_convergence_ep(g: pd.DataFrame, delta: float = 0.001,
                        n_tail: int = 10) -> Optional[int]:
    if len(g) < 2:
        return None
    g = g.sort_values('episodes').reset_index(drop=True)
    n = min(n_tail, len(g))
    final_10k = g['eval_return'].iloc[-n:].mean()
    if abs(final_10k) < 1e-9:
        return None
    threshold = delta * abs(final_10k)
    for _, row in g.iterrows():
        if abs(row['eval_return'] - final_10k) <= threshold:
            return int(row['episodes'])
    return None


# -----------------------------
# Per-algo final summary
# -----------------------------
def per_algo_summary(df: pd.DataFrame) -> pd.DataFrame:
    """For each algo: across seeds — final-return mean ± SE, conv-ep mean."""
    rows = []
    for algo, g in df.groupby('algo'):
        finals, conv_eps = [], []
        for seed, gs in g.groupby('seed'):
            gs = gs.sort_values('episodes')
            if len(gs):
                finals.append(float(gs['eval_return'].iloc[-1]))
            ep = find_convergence_ep(gs)
            if ep is not None:
                conv_eps.append(ep)
        finals = np.asarray(finals); conv_eps = np.asarray(conv_eps)
        rows.append(dict(
            algo=algo, n_seeds=len(finals),
            final_mean=finals.mean() if len(finals) else np.nan,
            final_se=finals.std() / np.sqrt(len(finals)) if len(finals) > 1 else 0.0,
            conv_mean_k=conv_eps.mean() / 1000 if len(conv_eps) else np.nan,
            inadm_final_mean=g[g['episodes'] == g['episodes'].max()]['inadm_rate'].mean(),
        ))
    return pd.DataFrame(rows).set_index('algo')


# -----------------------------
# Table 1 — main results
# -----------------------------
def table1_main(df: pd.DataFrame, refs: dict, out_dir: Path):
    summ = per_algo_summary(df)
    md = ['# Table 1 — Main results',
          '',
          'All numbers measured by us. Reference values (Random/Expert/Optimal) are',
          'computed exactly on env dynamics; trained values are mean ± SE over seeds.',
          '',
          '| Method | Final return | Episodes-to-converge (k) |',
          '|---|---|---|',
          f'| Random (reference)            | {refs["random"]:.3f} | — |',
          f'| Expert / clinician (reference)| {refs["expert"]:.3f} | — |',
          f'| Optimal (VI, oracle)          | {refs["optimal"]:.3f} | — |',
          '| | | |']
    for group_name, tags in GROUPING:
        md.append(f'| **{group_name}** | | |')
        for tag in tags:
            if tag not in summ.index:
                md.append(f'| {PRETTY[tag]} | (no data) | — |')
                continue
            r = summ.loc[tag]
            ret = f'{r["final_mean"]:.3f} ± {r["final_se"]:.3f}'
            conv = f'{r["conv_mean_k"]:.0f}' if pd.notna(r['conv_mean_k']) else '—'
            md.append(f'| {PRETTY[tag]} | {ret} | {conv} |')
    (out_dir / 'e1_main_table.md').write_text('\n'.join(md) + '\n')
    summ.to_csv(out_dir / 'e1_main_table.csv')
    print('wrote e1_main_table.{md,csv}')


# -----------------------------
# Figure 1 — learning curves
# -----------------------------
def _interp_to_grid(sub: pd.DataFrame, grid: np.ndarray, col: str) -> np.ndarray:
    """Interpolate per-seed eval column onto a common episode grid.
    Returns (n_seeds, len(grid)) array; entries past a seed's max ep are NaN."""
    rows = []
    for seed, gs in sub.groupby('seed'):
        gs = gs.sort_values('episodes')
        eps = gs['episodes'].values.astype(float)
        ys = gs[col].values.astype(float)
        if len(eps) == 0:
            continue
        y_grid = np.interp(grid, eps, ys,
                           left=np.nan, right=np.nan)
        # Mask out grid points beyond this seed's last checkpoint
        y_grid[grid > eps.max()] = np.nan
        y_grid[grid < eps.min()] = np.nan
        rows.append(y_grid)
    if not rows:
        return np.zeros((0, len(grid)))
    return np.vstack(rows)


def _plot_curves(df, algos, out_path: Path, title: str, colors=None,
                 grid_step: int = 1000):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    palette = plt.cm.tab10(np.linspace(0, 1, max(len(algos), 4)))
    # Common episode grid (max ep across all algos in this plot)
    max_ep = int(df[df['algo'].isin(algos)]['episodes'].max())
    grid = np.arange(grid_step, max_ep + 1, grid_step, dtype=float)

    for i, algo in enumerate(algos):
        sub = df[df['algo'] == algo]
        if sub.empty: continue
        Y_r = _interp_to_grid(sub, grid, 'eval_return')
        Y_l = _interp_to_grid(sub, grid, 'eval_ep_len')
        if Y_r.size == 0: continue
        n_per = np.sum(~np.isnan(Y_r), axis=0)
        m_r = np.nanmean(Y_r, axis=0); s_r = np.nanstd(Y_r, axis=0, ddof=1) / np.sqrt(np.maximum(n_per, 1))
        m_l = np.nanmean(Y_l, axis=0); s_l = np.nanstd(Y_l, axis=0, ddof=1) / np.sqrt(np.maximum(n_per, 1))
        valid = ~np.isnan(m_r)
        c = colors[algo] if colors else palette[i]
        axes[0].plot(grid[valid], m_r[valid], label=PRETTY.get(algo, algo), color=c, lw=1.8)
        axes[0].fill_between(grid[valid], (m_r - s_r)[valid], (m_r + s_r)[valid],
                             alpha=0.25, color=c, linewidth=0)
        axes[1].plot(grid[valid], m_l[valid], label=PRETTY.get(algo, algo), color=c, lw=1.8)
        axes[1].fill_between(grid[valid], (m_l - s_l)[valid], (m_l + s_l)[valid],
                             alpha=0.25, color=c, linewidth=0)
    axes[0].axhline(0.88, ls='--', color='k', lw=0.6); axes[0].axhline(0.78, ls=':', color='gray', lw=0.6)
    axes[0].set_xlabel('Episodes'); axes[0].set_ylabel('Average return')
    axes[0].set_title(title); axes[0].legend(fontsize=8, loc='lower right')
    axes[0].set_ylim(0.74, 0.90); axes[0].grid(True, alpha=0.3)
    axes[1].axhline(13.27, ls='--', color='k', lw=0.6)
    axes[1].set_xlabel('Episodes'); axes[1].set_ylabel('Episode length')
    axes[1].set_title('Average episode length'); axes[1].legend(fontsize=8, loc='lower right')
    axes[1].grid(True, alpha=0.3)
    fig.suptitle('Each curve: 5 seeds, shaded ±1 SE', y=1.02, fontsize=9, style='italic')
    fig.tight_layout(); fig.savefig(out_path, dpi=140, bbox_inches='tight'); plt.close(fig)


def _plot_curves_all_big(df, out_path: Path, grid_step: int = 1000,
                         metric: str = 'eval_return',
                         ylabel: str = 'Average return (smoothed)',
                         ylim: tuple = (0.755, 0.895),
                         hlines: list = None,
                         legend_loc: str = 'upper left',
                         suptitle: str | None = None):
    """One panel per contribution tier, smoothed curves.
    Used for both return (Fig 1) and episode-length (Fig A1)."""
    # Fold the C2 single-method panel into the AA-MBRL + priors panel,
    # and add AA-PPO as the base reference inside the AA-PPO + priors panel.
    groups = [
        (gname, tags) for (gname, tags) in GROUPING
        if gname != 'C2 — Model-based + mask'
    ]
    for i, (gname, tags) in enumerate(groups):
        if 'AA-MBRL + extra' in gname:
            groups[i] = ('C2/C3 — AA-MBRL ($\\pm$ extra priors)',
                         ['AA_MBRL_greedy'] + tags)
        elif 'AA-PPO + extra' in gname:
            groups[i] = ('C3 — AA-PPO ($\\pm$ extra priors)',
                         ['AA_PPO_T'] + tags)
    n_groups = len(groups)
    ncols = 2
    nrows = (n_groups + ncols - 1) // ncols
    fig, axes_grid = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows),
                                  sharey=True)
    axes = axes_grid.flatten() if nrows * ncols > 1 else [axes_grid]
    cmaps = [plt.cm.Greys, plt.cm.Blues, plt.cm.Reds, plt.cm.Greens, plt.cm.Purples]
    max_ep = int(df['episodes'].max())
    grid = np.arange(grid_step, max_ep + 1, grid_step, dtype=float)
    smooth_win = 10

    hlines = hlines or []
    for gi, (gname, tags) in enumerate(groups):
        ax = axes[gi]
        cmap = cmaps[gi % len(cmaps)]
        for ti, tag in enumerate(tags):
            sub = df[df['algo'] == tag]
            if sub.empty: continue
            Y = _interp_to_grid(sub, grid, metric)
            if Y.size == 0: continue
            n_per = np.sum(~np.isnan(Y), axis=0)
            m = np.nanmean(Y, axis=0)
            s = np.nanstd(Y, axis=0, ddof=1) / np.sqrt(np.maximum(n_per, 1))
            m_s = pd.Series(m).rolling(smooth_win, min_periods=1, center=True).mean().values
            s_s = pd.Series(s).rolling(smooth_win, min_periods=1, center=True).mean().values
            valid = ~np.isnan(m_s)
            color = cmap(0.45 + 0.45 * ti / max(1, len(tags) - 1))
            ax.plot(grid[valid], m_s[valid], label=PRETTY[tag], color=color, lw=2.0)
            ax.fill_between(grid[valid], (m_s - s_s)[valid], (m_s + s_s)[valid],
                            alpha=0.20, color=color, linewidth=0)
        for (yv, ls, col) in hlines:
            ax.axhline(yv, ls=ls, color=col, lw=0.7, alpha=0.7)
        ax.set_xlabel('Training episodes', fontsize=10)
        if gi % ncols == 0:
            ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(gname, fontsize=10.5)
        ax.set_ylim(*ylim); ax.grid(True, alpha=0.3)
        ax.set_xlim(0, max_ep * 1.01)
        # Per-panel placement: top row → upper-left, bottom row → lower-right
        row = gi // ncols
        per_loc = 'upper left' if row == 0 else 'lower right'
        ax.legend(fontsize=9, loc=per_loc, framealpha=0.92)

    # Hide unused subplots
    for gi in range(n_groups, len(axes)):
        axes[gi].set_visible(False)

    if suptitle:
        fig.suptitle(suptitle, fontsize=11, y=1.00)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches='tight')
    plt.close(fig)


def figure1_curves(df: pd.DataFrame, out_dir: Path):
    """Main-paper figures 1 and 2 — per-tier 2x2 panels for return and ep length."""
    # Fig 1 — per-tier learning curves (average return)
    _plot_curves_all_big(
        df, out_dir / 'fig1_return_tiers.png',
        metric='eval_return',
        ylabel='Average return (smoothed)',
        ylim=(0.755, 0.895),
        hlines=[(0.875, '--', 'k'), (0.78, ':', 'gray')],
        suptitle='Per-tier learning curves — 5 seeds, shaded $\\pm$1 SE; '
                 'dashed: oracle 0.875; dotted: random/expert 0.78',
    )
    # Fig 2 — per-tier average episode length (clinician avg ~13.27)
    _plot_curves_all_big(
        df, out_dir / 'fig2_eplen_tiers.png',
        metric='eval_ep_len',
        ylabel='Average episode length (smoothed)',
        ylim=(6.5, 14.5),
        hlines=[(13.27, '--', 'k')],
        suptitle='Per-tier average episode length — 5 seeds, shaded $\\pm$1 SE; '
                 'dashed: clinician mean 13.27',
    )
    # Save per-checkpoint CSV for reproducibility
    rows = []
    for algo, sub in df.groupby('algo'):
        piv_r = sub.pivot_table(index='episodes', columns='seed', values='eval_return')
        piv_l = sub.pivot_table(index='episodes', columns='seed', values='eval_ep_len')
        for ep in piv_r.index:
            rows.append(dict(algo=algo, episodes=int(ep),
                             return_mean=float(piv_r.loc[ep].mean()),
                             return_se=float(piv_r.loc[ep].sem(skipna=True)),
                             eplen_mean=float(piv_l.loc[ep].mean()) if ep in piv_l.index else float('nan'),
                             eplen_se=float(piv_l.loc[ep].sem(skipna=True)) if ep in piv_l.index else float('nan'),
                             n_seeds=int(piv_r.loc[ep].notna().sum())))
    pd.DataFrame(rows).to_csv(out_dir / 'fig1_2_curves.csv', index=False)
    print('wrote fig1_return_tiers.png + fig2_eplen_tiers.png + fig1_2_curves.csv')


def figure2_forest(df: pd.DataFrame, refs: dict, out_dir: Path):
    """Fig 2 — horizontal forest plot: final return ± SE for every method,
    grouped by contribution tier, oracle/random reference lines."""
    # Per-seed last value (matches Table 1)
    def _stat(algo):
        g = df[df['algo'] == algo]
        if g.empty: return None
        finals = g.sort_values(['seed', 'episodes']).groupby('seed')['eval_return'].last().values
        return finals.mean(), finals.std() / np.sqrt(len(finals)) if len(finals) > 1 else 0.0

    groups = [
        ('Baselines',                ['Sarsa', 'QLearning', 'DQN_T', 'PPO_T'],
         '#888888'),
        ('C1 — mask',                ['AA_Sarsa', 'AA_QLearning', 'AA_DQN_T', 'AA_PPO_T'],
         '#1f77b4'),
        ('C2 — model + mask',        ['AA_MBRL_greedy'],
         '#d62728'),
        ('C3 — AA-MBRL + P3/P4',     ['AA_MBRL_Shaped', 'AA_MBRL_KL', 'AA_MBRL_Full'],
         '#2ca02c'),
        ('C3 — AA-PPO + P3/P4',      ['AA_PPO_Shaped', 'AA_PPO_KL', 'AA_PPO_Full'],
         '#9467bd'),
    ]

    rows = []
    for gname, tags, color in groups:
        for tag in tags:
            s = _stat(tag)
            if s is None: continue
            rows.append(dict(group=gname, tag=tag, label=PRETTY[tag],
                             mean=s[0], se=s[1], color=color))
    # Reverse so first listed group appears at the TOP of the plot
    # (matplotlib y-axis goes bottom-up; we want top-down reading)
    rows_per_group = []
    for gname, tags, color in groups:
        gr = [r for r in rows if r['group'] == gname]
        rows_per_group.append((gname, color, gr))
    rows_per_group = list(reversed(rows_per_group))

    flat = []
    group_spans = []  # (start_idx, end_idx, gname, color)
    for gname, color, gr in rows_per_group:
        start = len(flat)
        flat.extend(gr)
        group_spans.append((start, len(flat) - 1, gname, color))

    fig, ax = plt.subplots(figsize=(8.4, 0.34 * len(flat) + 1.5))
    y = np.arange(len(flat))
    for i, r in enumerate(flat):
        ax.errorbar(r['mean'], y[i], xerr=r['se'], fmt='o',
                    color=r['color'], ecolor=r['color'],
                    markersize=7, elinewidth=1.7, capsize=3.5)
    ax.set_yticks(y)
    ax.set_yticklabels([r['label'] for r in flat], fontsize=10)
    ax.set_ylim(-0.7, len(flat) - 0.3)

    # Reference verticals
    ax.axvline(0.875, ls='--', color='k', lw=1.1, alpha=0.8,
               label='Optimal-VI 0.875')
    ax.axvline(refs['expert'], ls=':', color='gray', lw=1.0, alpha=0.8,
               label=f"Expert / random {refs['expert']:.2f}")

    # Group separators + right-side group banner
    for (start, end, gname, color) in group_spans:
        if start > 0:
            ax.axhline(start - 0.5, color='lightgray', lw=0.7)
        # banner on the right margin (outside the data x-range)
        mid = (start + end) / 2.0
        ax.text(1.012, mid, gname, fontsize=9, color=color,
                style='italic', va='center', ha='left',
                transform=ax.get_yaxis_transform())

    ax.set_xlabel('Final return (mean ± 1 SE over 5 seeds)', fontsize=11)
    ax.set_xlim(0.755, 0.893)
    ax.grid(True, axis='x', alpha=0.3)
    ax.legend(fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.08),
              ncol=2, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out_dir / 'fig3_forest.png', dpi=160, bbox_inches='tight')
    fig.savefig(out_dir / 'fig3_forest.pdf', bbox_inches='tight')
    plt.close(fig)
    print('wrote fig3_forest.{png,pdf}')


# -----------------------------
# Table 2 — mask ablation
# -----------------------------
def table2_mask_ablation(df: pd.DataFrame, out_dir: Path):
    pairs = [('Sarsa', 'AA_Sarsa'),
             ('QLearning', 'AA_QLearning'),
             ('PPO_T', 'AA_PPO_T'),
             ('DQN_T', 'AA_DQN_T')]
    rows = []
    for base, aa in pairs:
        gb = df[df['algo'] == base]; ga = df[df['algo'] == aa]
        if gb.empty or ga.empty:
            rows.append(dict(algo=base, no_mask=np.nan, with_mask=np.nan,
                             delta=np.nan, p_val=np.nan)); continue
        finals_b = gb.sort_values(['seed','episodes']).groupby('seed')['eval_return'].last().values
        finals_a = ga.sort_values(['seed','episodes']).groupby('seed')['eval_return'].last().values
        # Match by seed (pairing)
        seeds = sorted(set(gb['seed'].unique()) & set(ga['seed'].unique()))
        if not seeds:
            rows.append(dict(algo=base, no_mask=np.nan, with_mask=np.nan,
                             delta=np.nan, p_val=np.nan)); continue
        b = np.array([gb[gb['seed']==s].sort_values('episodes')['eval_return'].iloc[-1] for s in seeds])
        a = np.array([ga[ga['seed']==s].sort_values('episodes')['eval_return'].iloc[-1] for s in seeds])
        if len(seeds) >= 2:
            tres = scistats.ttest_rel(a, b)
            p = float(tres.pvalue)
        else:
            p = np.nan
        rows.append(dict(algo=PRETTY[base], no_mask=b.mean(), with_mask=a.mean(),
                         delta=a.mean() - b.mean(), p_val=p,
                         no_mask_se=b.std() / np.sqrt(len(b)),
                         with_mask_se=a.std() / np.sqrt(len(a)),
                         n_seeds=len(seeds)))
    abl = pd.DataFrame(rows)
    abl.to_csv(out_dir / 'e3_mask_ablation.csv', index=False)
    md = ['# Table 2 — Mask ablation (C1)', '',
          'Paired comparison of each baseline vs its AA variant. Δ > 0 means the mask helps.',
          '',
          '| Algorithm | No-mask | + Mask | Δ | paired-t p |',
          '|---|---|---|---|---|']
    for _, row in abl.iterrows():
        if pd.isna(row['no_mask']):
            md.append(f"| {row['algo']} | (missing) | | | |")
        else:
            md.append(f"| {row['algo']} | {row['no_mask']:.3f}±{row['no_mask_se']:.3f}"
                      f" | {row['with_mask']:.3f}±{row['with_mask_se']:.3f}"
                      f" | {row['delta']:+.3f} | {row['p_val']:.3f} |")
    (out_dir / 'e3_mask_ablation.md').write_text('\n'.join(md) + '\n')
    print('wrote e3_mask_ablation.{csv,md}')


# -----------------------------
# Table 3 — AA-MBRL ablation
# -----------------------------
def table3_mbrl_ablation(df: pd.DataFrame, out_dir: Path):
    """C2 ablation: 2×2 of {SOFA shaping} × {KL-to-expert} on top of AA-MBRL."""
    cells = {
        ('no_shape', 'no_kl'): 'AA_MBRL_greedy',
        ('no_shape', 'kl'):    'AA_MBRL_KL',
        ('shape', 'no_kl'):    'AA_MBRL_Shaped',
        ('shape', 'kl'):       'AA_MBRL_Full',
    }
    def _stat(algo):
        g = df[df['algo'] == algo]
        if g.empty: return (np.nan, np.nan, 0)
        finals = g.sort_values(['seed','episodes']).groupby('seed')['eval_return'].last().values
        return (finals.mean(),
                finals.std()/np.sqrt(len(finals)) if len(finals) > 1 else 0.0,
                len(finals))

    rows = []
    for (s, k), algo in cells.items():
        m, se, n = _stat(algo)
        rows.append(dict(shaping=s, kl=k, algo=PRETTY[algo],
                         final=m, se=se, n=n))
    pd.DataFrame(rows).to_csv(out_dir / 'e4_mbrl_ablation.csv', index=False)

    md = ['# Table 3 — AA-MBRL prior ablation (C2 → C3, 2×2)', '',
          '| | No KL | + KL-to-expert |',
          '|---|---|---|']
    for shape_lbl, shape_key in [('No shaping', 'no_shape'), ('+ SOFA shaping', 'shape')]:
        row_cells = [shape_lbl]
        for kl_key in ['no_kl', 'kl']:
            algo = cells[(shape_key, kl_key)]
            m, se, n = _stat(algo)
            if pd.isna(m):
                row_cells.append('(no data)')
            else:
                row_cells.append(f'**{PRETTY[algo]}**: {m:.3f} ± {se:.3f}')
        md.append('| ' + ' | '.join(row_cells) + ' |')
    (out_dir / 'e4_mbrl_ablation.md').write_text('\n'.join(md) + '\n')
    print('wrote e4_mbrl_ablation.{csv,md}')


# -----------------------------
# Table 4 — AA-PPO prior ablation (2×2)
# -----------------------------
def table4_ppo_prior(df: pd.DataFrame, out_dir: Path):
    cells = {
        ('no_shape', 'no_kl'): 'AA_PPO_T',
        ('no_shape', 'kl'):    'AA_PPO_KL',
        ('shape', 'no_kl'):    'AA_PPO_Shaped',
        ('shape', 'kl'):       'AA_PPO_Full',
    }
    def _stat(algo):
        g = df[df['algo'] == algo]
        if g.empty: return (np.nan, np.nan, 0)
        finals = g.sort_values(['seed','episodes']).groupby('seed')['eval_return'].last().values
        return (finals.mean(),
                finals.std()/np.sqrt(len(finals)) if len(finals) > 1 else 0.0,
                len(finals))

    rows = []
    for (s, k), algo in cells.items():
        m, se, n = _stat(algo)
        rows.append(dict(shaping=s, kl=k, algo=PRETTY[algo],
                         final=m, se=se, n=n))
    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / 'e5_ppo_prior_ablation.csv', index=False)

    md = ['# Table 4 — AA-PPO prior ablation (C3, 2×2)', '',
          '| | No KL | + KL-to-expert |',
          '|---|---|---|']
    for shape_lbl, shape_key in [('No shaping', 'no_shape'), ('+ SOFA shaping', 'shape')]:
        row_cells = [shape_lbl]
        for kl_key in ['no_kl', 'kl']:
            algo = cells[(shape_key, kl_key)]
            m, se, n = _stat(algo)
            if pd.isna(m):
                row_cells.append('(no data)')
            else:
                row_cells.append(f'**{PRETTY[algo]}**: {m:.3f} ± {se:.3f}')
        md.append('| ' + ' | '.join(row_cells) + ' |')
    (out_dir / 'e5_ppo_prior_ablation.md').write_text('\n'.join(md) + '\n')
    print('wrote e5_ppo_prior_ablation.{csv,md}')


# -----------------------------
# Figure 2 — SOFA-stratified
# -----------------------------
def _exact_V_pi(pi_mat, tx, r):
    R_sa = (tx * r).sum(axis=2)
    R_pi = (pi_mat * R_sa).sum(axis=1)
    P_pi = (pi_mat[..., None] * tx).sum(axis=1)
    V = np.zeros(NS)
    for _ in range(5000):
        V_new = R_pi + P_pi @ V
        if np.max(np.abs(V_new - V)) < 1e-10:
            V = V_new; break
        V = V_new
    return V


def figure2_sofa(df: pd.DataFrame, refs: dict, out_dir: Path):
    import gymnasium as gym
    import icu_sepsis  # noqa
    e = gym.make('Sepsis/ICU-Sepsis-v2')
    sofa = np.asarray(e.unwrapped.sofa_scores, dtype=np.float64)

    buckets = {'Low (SOFA<5)': (-np.inf, 5),
               'Mid (5≤·<10)': (5, 10),
               'High (≥10)':   (10, np.inf)}
    bucket_d0 = {}
    for name, (lo, hi) in buckets.items():
        m = (sofa >= lo) & (sofa < hi)
        w = refs['d0'] * m
        if w.sum() < 1e-9:
            w = m.astype(np.float64)
        w = w / w.sum()
        bucket_d0[name] = w

    def det_to_mat(pi_arr):
        m = np.zeros((NS, NA)); m[np.arange(NS), pi_arr.astype(int)] = 1.0; return m

    methods = {
        'Random': refs['pi_random'],
        'Expert': refs['pi_expert'],
        'Optimal (VI)': det_to_mat(refs['pi_opt']),
    }
    # Load trained policies (mode-of-action across seeds)
    for prefix in ['PPO_T', 'AA_PPO_T', 'DQN_T', 'AA_DQN_T',
                   'AA_QLearning', 'AA_MBRL_greedy',
                   'AA_MBRL_Shaped', 'AA_MBRL_KL', 'AA_MBRL_Full',
                   'AA_PPO_Shaped', 'AA_PPO_KL', 'AA_PPO_Full']:
        files = sorted(RAW_DIR.glob(f'policy_{prefix}_s*.npy'))
        if not files: continue
        pis = np.stack([np.load(f) for f in files]).astype(np.int64)
        mode_pi = np.array([np.bincount(pis[:, s], minlength=NA).argmax() for s in range(NS)])
        methods[PRETTY[prefix]] = det_to_mat(mode_pi)

    rows = []
    for mname, pi_mat in methods.items():
        V = _exact_V_pi(pi_mat, refs['tx'], refs['r'])
        row = {'policy': mname}
        for bname, w in bucket_d0.items():
            row[bname] = float(w @ V)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / 'e6_sofa_table.csv', index=False)

    # Top-5 picks for headline bar chart
    headline = ['Random', 'Expert', 'Optimal (VI)', 'PPO (tabular)', 'AA-PPO']
    # Add the best of our additions if available
    for extra in ['AA-MBRL', 'AA-MBRL-KL']:
        if extra in out['policy'].values:
            headline.append(extra)
    headline = [p for p in headline if p in out['policy'].values][:6]
    sub = out[out['policy'].isin(headline)].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9, 4.3))
    x = np.arange(len(buckets)); n_pol = len(sub)
    width = 0.9 / n_pol
    cmap = plt.cm.tab10
    for i, (_, row) in enumerate(sub.iterrows()):
        vals = [row[k] for k in buckets]
        ax.bar(x + (i - (n_pol - 1) / 2) * width, vals, width=width,
               label=row['policy'], color=cmap(i))
    ax.set_xticks(x); ax.set_xticklabels(list(buckets.keys()))
    ax.set_ylabel('Expected survival (V_π weighted by bucket d₀)')
    ax.axhline(0.88, ls='--', color='k', lw=0.6, alpha=0.6)
    ax.legend(fontsize=8, loc='lower left', ncol=2)
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_ylim(0.55, 0.95)
    ax.set_title('SOFA-stratified expected survival')
    fig.tight_layout(); fig.savefig(out_dir / 'e6_sofa_bars.png', dpi=140); plt.close(fig)

    md = ['# Figure 2 — SOFA-stratified expected survival', '',
          '| Policy | ' + ' | '.join(buckets.keys()) + ' |',
          '|' + '---|' * (len(buckets) + 1)]
    for _, row in out.iterrows():
        md.append(f"| {row['policy']} | " + ' | '.join(f"{row[k]:.3f}" for k in buckets) + ' |')
    (out_dir / 'e6_sofa_table.md').write_text('\n'.join(md) + '\n')
    print('wrote e6_sofa_bars.png + e6_sofa_table.{csv,md}')


# -----------------------------
# Inadmissibility diagnostic
# -----------------------------
def table_inadm(df: pd.DataFrame, out_dir: Path):
    """Final inadm rate per algo (average over seeds and final checkpoint window)."""
    rows = []
    for algo, g in df.groupby('algo'):
        # Average final 5 checkpoints * 5 seeds
        gs = g.sort_values(['seed','episodes'])
        finals = []
        for seed, gss in gs.groupby('seed'):
            finals.extend(gss['inadm_rate'].tail(5).tolist())
        rows.append(dict(algo=PRETTY.get(algo, algo),
                         inadm_rate=np.nanmean(finals) if finals else np.nan,
                         n_obs=len(finals)))
    out = pd.DataFrame(rows).sort_values('inadm_rate', ascending=False)
    out.to_csv(out_dir / 'e7_inadm_diag.csv', index=False)
    md = ['# Inadmissibility diagnostic', '',
          'Train-time fraction of actions sampled outside A(s).',
          '',
          '| Method | Inadm rate (end of training) |',
          '|---|---|']
    for _, row in out.iterrows():
        v = f"{row['inadm_rate']:.4f}" if pd.notna(row['inadm_rate']) else '—'
        md.append(f"| {row['algo']} | {v} |")
    (out_dir / 'e7_inadm_diag.md').write_text('\n'.join(md) + '\n')
    print('wrote e7_inadm_diag.{csv,md}')


# -----------------------------
def main(only: str | None):
    df = load_all()
    print(f'Loaded {len(df)} rows across {df["algo"].nunique()} algorithms.')
    dyn = get_dynamics()
    refs = compute_references(dyn)
    print(f'Reference values — Random: {refs["random"]:.3f}, '
          f'Expert: {refs["expert"]:.3f}, Optimal: {refs["optimal"]:.3f}')

    todo = ['e1', 'e2', 'e3', 'e4', 'e5', 'e6', 'e7', 'e8'] if only is None else [only]
    if 'e1' in todo: table1_main(df, refs, SUMMARY_DIR)
    if 'e2' in todo: figure1_curves(df, FIG_DIR)
    if 'e3' in todo: table2_mask_ablation(df, SUMMARY_DIR)
    if 'e4' in todo: table3_mbrl_ablation(df, SUMMARY_DIR)
    if 'e5' in todo: table4_ppo_prior(df, SUMMARY_DIR)
    if 'e6' in todo: figure2_sofa(df, refs, FIG_DIR)
    if 'e7' in todo: table_inadm(df, SUMMARY_DIR)
    if 'e8' in todo: figure2_forest(df, refs, FIG_DIR)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--only', choices=['e1', 'e2', 'e3', 'e4', 'e5', 'e6', 'e7', 'e8'], default=None)
    args = p.parse_args()
    main(args.only)
