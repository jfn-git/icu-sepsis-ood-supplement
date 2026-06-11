"""Rebuttal experiment 05 — masking LOCATION vs INITIALIZATION (R4 follow-up).

R4 follow-up ("Clarification on initialization ablation"): the deployed-unsupported rate going to
zero is "largely by construction" once selection is restricted to A_adm(s); the interesting metric
is the *learned value / value gap*. Under optimistic init, behavior-only masking attains a much
smaller distance-to-V* (0.021) than the original zero-init full-mask result (0.069). The reviewer
asks us to compare behavior-only and full masking *under the same initialization*, to SEPARATE the
effect of initialization from the effect of masking LOCATION (behavior vs. target).

This script runs all three arms under matched initializations (zero | optimistic | random), so the
2x2 {behavior_only, full_mask} x {zero, optimistic} distance-to-V* is directly comparable:

    vanilla        : no masking                     (mask_behavior=False, mask_target=False)
    behavior_only  : mask selection only            (mask_behavior=True,  mask_target=False)
    full_mask      : mask selection AND target max  (mask_behavior=True,  mask_target=True)

Same self-contained sampler / hyperparameters / seeds as experiment 04, so vanilla and
behavior_only reproduce the numbers already reported to the reviewer; full_mask is the new arm.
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

SEEDS = [0, 1, 2]
NUM_EPISODES = 50_000
TERMS = set(TERMINAL_STATES)
NT = np.array([s for s in range(N_STATES) if s not in TERMINAL_STATES], dtype=np.int64)


def init_Q(kind, rng):
    if kind == "zero":
        return np.zeros((N_STATES, N_ACTIONS))
    if kind == "optimistic":
        return np.ones((N_STATES, N_ACTIONS))           # max achievable return is 1.0
    if kind == "random":
        return rng.uniform(0.0, 0.1, size=(N_STATES, N_ACTIONS))
    raise ValueError(kind)


def train(tx, r, d0, adm_list, mask, *, seed, q_init, mask_behavior, mask_target,
          eps_start=1.0, eps_end=0.05, decay=10_000, num_episodes=NUM_EPISODES,
          alpha=0.1, gamma=1.0):
    rng = np.random.default_rng(seed)
    Q = init_Q(q_init, rng)
    states = np.arange(N_STATES)
    adm_arr = [np.asarray(adm_list[s], dtype=np.int64) for s in range(N_STATES)]
    for ep in range(num_episodes):
        eps = eps_end if ep >= decay else eps_start + (eps_end - eps_start) * (ep / decay)
        s = int(rng.choice(states, p=d0)); steps = 0
        while s not in TERMS and steps < 1000:
            adm = adm_arr[s]
            if mask_behavior and adm.size:
                if rng.random() < eps:
                    a = int(rng.choice(adm))
                else:
                    qa = Q[s, adm]; a = int(adm[np.flatnonzero(qa == qa.max())[0]])
            else:
                if rng.random() < eps:
                    a = int(rng.integers(0, N_ACTIONS))
                else:
                    row = Q[s]; a = int(np.flatnonzero(row == row.max())[0])
            sn = int(rng.choice(states, p=tx[s, a]))
            reward = float(r[s, a, sn])
            adm_sn = adm_arr[sn]
            if sn in TERMS:
                target = reward
            elif mask_target and adm_sn.size:
                target = reward + gamma * Q[sn, adm_sn].max()   # target restricted to Adm(sn)
            else:
                target = reward + gamma * Q[sn].max()           # target UNMASKED
            Q[s, a] += alpha * (target - Q[s, a])
            s = sn; steps += 1
    # greedy extraction (any masked arm restricts deployment to admissible)
    if mask_behavior or mask_target:
        pi = np.where(mask, Q, -np.inf).argmax(axis=1).astype(np.int64)
    else:
        pi = Q.argmax(axis=1).astype(np.int64)
    return Q, pi


def evaluate(Q, pi, tx, r, V_star, d0, mask):
    V_pi = compute_Vpi(pi, tx, r, gamma=1.0, tol=1e-8)
    a = pi[NT]; unsup = float((~mask[NT, a]).mean())
    leak = []
    for s in NT:
        adm = np.flatnonzero(mask[s]); ina = np.flatnonzero(~mask[s])
        if adm.size and ina.size:
            leak.append(Q[s, ina].max() - Q[s, adm].max())
    return dict(dist_Vstar=float(distance_to_optimal(V_pi, V_star, d0)),
                value=float(d0 @ V_pi), unsupported=unsup,
                leakage=float(np.mean(leak)) if leak else float("nan"))


def agg(xs):
    a = np.array(xs, float); return {"mean": float(a.mean()), "std": float(a.std())}


def main():
    out_dir = Path(__file__).resolve().parent / "results"; out_dir.mkdir(parents=True, exist_ok=True)
    d = get_dynamics(make_env("mean"))
    tx, r, d0 = d["tx_mat"], d["r_mat"], d["d_0"]
    adm_list = d["admissible_actions"]; mask = admissible_mask_table(adm_list)
    _, V_star = compute_Vstar(tx, r, gamma=1.0, tol=1e-9)
    print(f"J* = {float(d0 @ V_star):.4f}\n")

    inits = ["zero", "optimistic", "random"]
    # (arm_name, mask_behavior, mask_target)
    arms = [("vanilla", False, False), ("behavior_only", True, False), ("full_mask", True, True)]

    results = {}
    for q_init in inits:
        results[q_init] = {}
        for arm_name, mb, mt in arms:
            runs = []
            for seed in SEEDS:
                Q, pi = train(tx, r, d0, adm_list, mask, seed=seed, q_init=q_init,
                              mask_behavior=mb, mask_target=mt, eps_end=0.05)
                runs.append(evaluate(Q, pi, tx, r, V_star, d0, mask))
            results[q_init][arm_name] = {k: agg([rr[k] for rr in runs]) for k in runs[0]}
            s = results[q_init][arm_name]
            print(f"  [init={q_init:>10}] {arm_name:>13} | gap={s['dist_Vstar']['mean']:.4f} "
                  f"value={s['value']['mean']:.3f} unsupp={s['unsupported']['mean']:.3f} "
                  f"leak={s['leakage']['mean']:+.3f}")
        print()

    # compact 2x2 the reviewer asked for: distance-to-V* by (arm x init)
    print("distance-to-V* (mean over seeds):")
    print(f"  {'':>13} " + " ".join(f"{i:>12}" for i in inits))
    for arm_name, _, _ in arms:
        print(f"  {arm_name:>13} " +
              " ".join(f"{results[i][arm_name]['dist_Vstar']['mean']:>12.4f}" for i in inits))

    json.dump({"seeds": SEEDS, "num_episodes": NUM_EPISODES, "results": results},
              open(out_dir / "masking_location_vs_init.json", "w"), indent=2)
    print(f"\nSaved -> {out_dir / 'masking_location_vs_init.json'}")


if __name__ == "__main__":
    main()
