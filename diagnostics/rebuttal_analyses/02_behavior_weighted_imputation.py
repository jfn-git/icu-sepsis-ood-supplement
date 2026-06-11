"""Rebuttal experiment 02 — behavior-policy-weighted imputation variant (R3 Q3).

R3 asks: the benchmark's `mean` strategy averages admissible transitions UNIFORMLY.
Did we test a BEHAVIOR-POLICY-WEIGHTED average (closer to "a random admissible action
under the empirical clinician distribution")?

We build an alternative imputed MDP in which every inadmissible row is replaced by the
clinician(expert)-policy-weighted average of the admissible rows in that state:

    P'(.|s, a_inadm) = sum_{a' in Adm(s)}  w(a'|s) * P(.|s,a'),
    w(a'|s) = pi_expert(a'|s) / sum_{a'' in Adm(s)} pi_expert(a''|s).

Admissible rows are left at their empirical values. We then train vanilla Q-learning by
sampling the alternative dynamics (custom self-contained sampler, same hyperparameters as
the paper) and evaluate EXACTLY against that MDP's own V*. We compare to the uniform-mean
MDP trained with the identical sampler, so the only difference is the averaging weights.

Prediction: the pathology persists. The imputed row is still a convex combination of
admissible transitions, so it is bounded below the admissible max and still "looks
competitive" during bootstrapping. The failure is a property of imputing a plausible value
for an unsupported action, not of the uniform weighting specifically.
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
    get_dynamics, make_env, N_ACTIONS, N_STATES, TERMINAL_STATES,
)
from src.deadend import state_occupancy  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
NUM_EPISODES = 50_000
TERMS = set(TERMINAL_STATES)
NT = np.array([s for s in range(N_STATES) if s not in TERMINAL_STATES], dtype=np.int64)


def eps_at(ep, e0=1.0, e1=0.05, decay=10_000):
    if ep >= decay:
        return e1
    return e0 + (e1 - e0) * (ep / max(1, decay))


def build_behavior_weighted_tx(tx, expert, admissible):
    """Replace inadmissible rows with expert-policy-weighted admissible average."""
    tx2 = tx.copy()
    for s in range(N_STATES):
        if s in TERMS:
            continue
        adm = list(admissible[s])
        if not adm:
            continue
        w = np.asarray(expert[s, adm], dtype=np.float64)
        w = w / w.sum() if w.sum() > 0 else np.full(len(adm), 1.0 / len(adm))
        weighted_row = (w[:, None] * tx[s, adm, :]).sum(axis=0)
        for a in range(N_ACTIONS):
            if a not in adm:
                tx2[s, a, :] = weighted_row
    return tx2


def train_vanilla_on_mdp(tx, r, d0, seed, num_episodes=NUM_EPISODES, alpha=0.1, gamma=1.0):
    """Self-contained vanilla (unmasked) Q-learning that samples the given dynamics."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((N_STATES, N_ACTIONS), dtype=np.float64)
    states = np.arange(N_STATES)
    inadm_steps = 0
    total = 0
    for ep in range(num_episodes):
        eps = eps_at(ep)
        s = int(rng.choice(states, p=d0))
        steps = 0
        while s not in TERMS and steps < 1000:
            if rng.random() < eps:
                a = int(rng.integers(0, N_ACTIONS))
            else:
                row = Q[s]
                ties = np.flatnonzero(row == row.max())
                a = int(ties[0]) if ties.size == 1 else int(rng.choice(ties))
            sn = int(rng.choice(states, p=tx[s, a]))
            reward = float(r[s, a, sn])
            if sn in TERMS:
                target = reward
            else:
                target = reward + gamma * Q[sn].max()
            Q[s, a] += alpha * (target - Q[s, a])
            s = sn
            steps += 1
            total += 1
    return Q


def metrics(Q, tx, r, V_star, d0, mask):
    pi = Q.argmax(axis=1).astype(np.int64)
    V_pi = compute_Vpi(pi, tx, r, gamma=1.0, tol=1e-8)
    gap = distance_to_optimal(V_pi, V_star, d0)
    a = pi[NT]
    inadm = (~mask[NT, a]).astype(np.float64)
    unw = float(inadm.mean())
    occ = state_occupancy(pi, tx, d0)[NT].astype(np.float64)
    occ = occ / occ.sum() if occ.sum() > 0 else occ
    occw = float((occ * inadm).sum())
    # Q-value leakage: max inadmissible Q - max admissible Q, averaged over NT
    leak = []
    for s in NT:
        adm = np.flatnonzero(mask[s])
        ina = np.flatnonzero(~mask[s])
        if ina.size and adm.size:
            leak.append(Q[s, ina].max() - Q[s, adm].max())
    leakage = float(np.mean(leak)) if leak else float("nan")
    return dict(dist_Vstar=float(gap), unsupported_unweighted=unw,
                unsupported_occupancy=occw, q_leakage=leakage,
                value_dweighted=float(d0 @ V_pi))


def agg(xs):
    a = np.array(xs, float)
    return {"mean": float(a.mean()), "std": float(a.std())}


def main():
    out_dir = Path(__file__).resolve().parent / "results"; out_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = make_env("mean")
    d = get_dynamics(env)
    tx, r, d0 = d["tx_mat"], d["r_mat"], d["d_0"]
    mask = admissible_mask_table(d["admissible_actions"])

    tx_uniform = tx                                   # shipped uniform-mean imputation
    tx_bw = build_behavior_weighted_tx(tx, d["expert_policy"], d["admissible_actions"])

    # sanity: inadmissible rows still valid distributions
    bad = []
    for s in NT[:50]:
        for a in range(N_ACTIONS):
            if a not in d["admissible_actions"][s]:
                if abs(tx_bw[s, a].sum() - 1.0) > 1e-9:
                    bad.append((int(s), int(a), float(tx_bw[s, a].sum())))
    print(f"row-sum check (first 50 NT states): {'OK' if not bad else bad[:3]}")

    _, Vstar_u = compute_Vstar(tx_uniform, r, gamma=1.0, tol=1e-9)
    _, Vstar_b = compute_Vstar(tx_bw, r, gamma=1.0, tol=1e-9)
    print(f"J*(uniform-mean) = {d0 @ Vstar_u:.4f}   J*(behavior-weighted) = {d0 @ Vstar_b:.4f}")

    res = {"uniform_mean": {"runs": []}, "behavior_weighted": {"runs": []}}
    for seed in SEEDS:
        Qu = train_vanilla_on_mdp(tx_uniform, r, d0, seed)
        Qb = train_vanilla_on_mdp(tx_bw, r, d0, seed)
        mu = metrics(Qu, tx_uniform, r, Vstar_u, d0, mask)
        mb = metrics(Qb, tx_bw, r, Vstar_b, d0, mask)
        res["uniform_mean"]["runs"].append(mu)
        res["behavior_weighted"]["runs"].append(mb)
        print(f"  seed{seed} | UNIFORM unsupp={mu['unsupported_unweighted']:.3f} gap={mu['dist_Vstar']:.4f} leak={mu['q_leakage']:+.3f}"
              f"  || BEHAVIOR-W unsupp={mb['unsupported_unweighted']:.3f} gap={mb['dist_Vstar']:.4f} leak={mb['q_leakage']:+.3f}")

    for k in res:
        runs = res[k]["runs"]
        res[k]["summary"] = {m: agg([r_[m] for r_ in runs]) for m in runs[0]}

    res["j_star_uniform"] = float(d0 @ Vstar_u)
    res["j_star_behavior_weighted"] = float(d0 @ Vstar_b)
    json.dump(res, open(out_dir / "behavior_weighted_imputation.json", "w"), indent=2)

    print("\n=== vanilla Q-learning under two imputation schemes (mean over 5 seeds) ===")
    for k in ("uniform_mean", "behavior_weighted"):
        s = res[k]["summary"]
        print(f"{k:>18} | unsupported(unw)={s['unsupported_unweighted']['mean']:.3f} "
              f"| occ-weighted={s['unsupported_occupancy']['mean']:.3f} "
              f"| dist-V*={s['dist_Vstar']['mean']:.4f} "
              f"| leakage={s['q_leakage']['mean']:+.3f}")
    print(f"\nSaved -> {out_dir / 'behavior_weighted_imputation.json'}")


if __name__ == "__main__":
    main()
