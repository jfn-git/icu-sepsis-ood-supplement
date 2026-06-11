"""Rebuttal experiment 01 — state-level analysis + weighted unsupported rates.

Answers, in one run:
  * R1 W2/3 + R2 Q2/minor1 : report deployed unsupported-action rate three ways
      - unweighted state fraction (paper's main-table convention)
      - d0-weighted (initial-state distribution)
      - policy-occupancy-weighted (stationary visitation)
  * R3 Q2                  : WHERE are unsupported actions selected? Stratify the
                             vanilla policy's unsupported-selection by SOFA, by
                             admissible-set size |Adm(s)|, and by visitation.
  * R2 Q1/major2 (proxy)   : |Adm(s)| stratification is a shipped-data proxy for
                             tau-robustness — if the pathology holds across states
                             with few vs many admissible actions, it is not an
                             artifact of the specific support-set sizes tau=20 yields.

Trains vanilla / behavior-mask / full-mask Q-learning with the paper's hyperparameters
(alpha=0.1, gamma=1, eps 1.0->0.05 over 10k eps, 50k episodes, 5 seeds).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "env_utils.py").exists())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.env_utils import (  # noqa: E402
    admissible_mask_table, compute_Vpi, compute_Vstar, distance_to_optimal,
    get_dynamics, make_env, N_STATES, TERMINAL_STATES,
)
from src.deadend import state_occupancy  # noqa: E402
from src.tabular_rl import greedy_policy_from_Q, train_q_learning  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
NUM_EPISODES = 50_000
NT = np.array([s for s in range(N_STATES) if s not in TERMINAL_STATES], dtype=np.int64)


def three_rates(pi, mask, tx, d0):
    """unweighted / d0-weighted / occupancy-weighted unsupported-action rate."""
    a = pi[NT]
    inadm = (~mask[NT, a]).astype(np.float64)          # 1 where greedy picks inadmissible
    unweighted = float(inadm.mean())
    d0nt = d0[NT].astype(np.float64)
    d0nt = d0nt / d0nt.sum() if d0nt.sum() > 0 else d0nt
    d0w = float((d0nt * inadm).sum())
    occ = state_occupancy(pi, tx, d0)[NT].astype(np.float64)
    occ = occ / occ.sum() if occ.sum() > 0 else occ
    occw = float((occ * inadm).sum())
    return unweighted, d0w, occw, inadm, occ


def agg(xs):
    a = np.array(xs, dtype=np.float64)
    return {"mean": float(a.mean()), "std": float(a.std())}


def main():
    out_dir = Path(__file__).resolve().parent / "results"; out_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = make_env("mean")
    d = get_dynamics(env)
    tx, r, d0 = d["tx_mat"], d["r_mat"], d["d_0"]
    _, V_star = compute_Vstar(tx, r, gamma=1.0, tol=1e-9)
    mask = admissible_mask_table(d["admissible_actions"])
    j_star = float(d0 @ V_star)
    adm_size = np.array([len(d["admissible_actions"][s]) for s in range(N_STATES)])
    sofa = np.asarray(d["sofa_scores"], dtype=np.float64)
    print(f"J* = {j_star:.4f}")

    configs = {
        "vanilla":      dict(use_mask=False),
        "behavior_only": dict(mask_behavior=True, mask_target=False),
        "full_mask":    dict(use_mask=True),
    }

    # --- weighted rates per config (5 seeds) ---
    weighted = {c: {"unweighted": [], "d0_weighted": [], "occupancy_weighted": [],
                    "dist_Vstar": []} for c in configs}
    vanilla_inadm_per_seed = []   # for state-level strata
    vanilla_occ_per_seed = []

    for cfg_name, kw in configs.items():
        for seed in SEEDS:
            e = make_env("mean", seed=seed)
            out = train_q_learning(e, num_episodes=NUM_EPISODES, alpha=0.1, gamma=1.0,
                                   eps_start=1.0, eps_end=0.05, eps_decay_episodes=10_000,
                                   seed=seed, log_every=10_000, **kw)
            use_mask = kw.get("use_mask", False) or kw.get("mask_behavior", False)
            pi = greedy_policy_from_Q(out["Q"], admissible_mask=mask if use_mask else None)
            V_pi = compute_Vpi(pi, tx, r, gamma=1.0, tol=1e-8)
            uw, d0w, occw, inadm, occ = three_rates(pi, mask, tx, d0)
            weighted[cfg_name]["unweighted"].append(uw)
            weighted[cfg_name]["d0_weighted"].append(d0w)
            weighted[cfg_name]["occupancy_weighted"].append(occw)
            weighted[cfg_name]["dist_Vstar"].append(distance_to_optimal(V_pi, V_star, d0))
            if cfg_name == "vanilla":
                vanilla_inadm_per_seed.append(inadm)
                vanilla_occ_per_seed.append(occ)
            print(f"  {cfg_name:>13} s{seed} | unw={uw:.3f} d0w={d0w:.3f} occw={occw:.3f}")

    weighted_summary = {c: {k: agg(v) for k, v in d_.items()} for c, d_ in weighted.items()}

    # --- state-level stratification of the VANILLA policy (R3 Q2 + tau proxy) ---
    inadm_mat = np.array(vanilla_inadm_per_seed)        # (n_seeds, |NT|)
    inadm_mean_state = inadm_mat.mean(axis=0)           # per-NT-state unsupported-selection freq

    adm_nt = adm_size[NT]
    sofa_nt = sofa[NT]

    def stratum(mask_bool, label):
        idx = np.where(mask_bool)[0]
        if idx.size == 0:
            return {"label": label, "n_states": 0, "unsupported_rate": None}
        # rate = mean over seeds of (mean unsupported among these states)
        per_seed = inadm_mat[:, idx].mean(axis=1)
        return {"label": label, "n_states": int(idx.size),
                "unsupported_rate_mean": float(per_seed.mean()),
                "unsupported_rate_std": float(per_seed.std())}

    # by admissible-set size
    adm_strata = [stratum(adm_nt == 1, "|Adm|=1"),
                  stratum((adm_nt >= 2) & (adm_nt <= 3), "|Adm|=2-3"),
                  stratum((adm_nt >= 4) & (adm_nt <= 5), "|Adm|=4-5"),
                  stratum(adm_nt >= 6, "|Adm|>=6")]
    # by SOFA quartile
    qs = np.quantile(sofa_nt, [0.25, 0.5, 0.75])
    sofa_strata = [stratum(sofa_nt <= qs[0], f"SOFA<= {qs[0]:.1f} (Q1)"),
                   stratum((sofa_nt > qs[0]) & (sofa_nt <= qs[1]), f"SOFA {qs[0]:.1f}-{qs[1]:.1f} (Q2)"),
                   stratum((sofa_nt > qs[1]) & (sofa_nt <= qs[2]), f"SOFA {qs[1]:.1f}-{qs[2]:.1f} (Q3)"),
                   stratum(sofa_nt > qs[2], f"SOFA> {qs[2]:.1f} (Q4)")]
    # by visitation (top-decile visited vs rest), using mean occupancy across seeds
    occ_mean = np.array(vanilla_occ_per_seed).mean(axis=0)
    occ_thresh = np.quantile(occ_mean, 0.90)
    visit_strata = [stratum(occ_mean >= occ_thresh, "top-10% visited"),
                    stratum(occ_mean < occ_thresh, "bottom-90% visited")]

    result = {
        "j_star": j_star,
        "num_episodes": NUM_EPISODES, "seeds": SEEDS,
        "weighted_rates": weighted_summary,
        "state_level_vanilla": {
            "by_admissible_set_size": adm_strata,
            "by_sofa_quartile": sofa_strata,
            "by_visitation": visit_strata,
        },
        "notes": "adm-size stratification doubles as a shipped-data tau-robustness proxy.",
    }
    json.dump(result, open(out_dir / "state_and_weighted.json", "w"), indent=2)

    print("\n=== WEIGHTED UNSUPPORTED-ACTION RATES (mean over 5 seeds) ===")
    for c, dd in weighted_summary.items():
        print(f"{c:>13} | unweighted={dd['unweighted']['mean']:.3f} "
              f"| d0-weighted={dd['d0_weighted']['mean']:.3f} "
              f"| occupancy-weighted={dd['occupancy_weighted']['mean']:.3f} "
              f"| dist-V*={dd['dist_Vstar']['mean']:.4f}")
    print("\n=== VANILLA unsupported-selection by |Adm(s)| (tau-robustness proxy) ===")
    for s in adm_strata:
        if s.get("unsupported_rate_mean") is not None:
            print(f"  {s['label']:>10} (n={s['n_states']:>3}): {s['unsupported_rate_mean']:.3f}")
    print("\n=== VANILLA unsupported-selection by SOFA quartile ===")
    for s in sofa_strata:
        if s.get("unsupported_rate_mean") is not None:
            print(f"  {s['label']:>22} (n={s['n_states']:>3}): {s['unsupported_rate_mean']:.3f}")
    print("\n=== VANILLA unsupported-selection by visitation ===")
    for s in visit_strata:
        if s.get("unsupported_rate_mean") is not None:
            print(f"  {s['label']:>20} (n={s['n_states']:>3}): {s['unsupported_rate_mean']:.3f}")
    print(f"\nSaved -> {out_dir / 'state_and_weighted.json'}")


if __name__ == "__main__":
    main()
