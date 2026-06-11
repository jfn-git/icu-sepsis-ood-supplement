"""Rebuttal experiment 04 — behavior-only robustness to Q-init & exploration (R2 Q4).

R2: "Does the behavior-only result remain unchanged under different Q-value initialization,
exploration schedules, or lower exploration rates? This matters because the mechanism claim
centers on sampling unsupported actions during learning."

We sweep, one factor at a time, the KEY contrast:
    vanilla (unmasked)            -> should keep failing (~0.785 value, ~87% unsupported, +0.46 leak)
    behavior-only mask            -> should keep fixing  (~0.069 gap, ~0% unsupported, negative leak)

Factors:
  * Q-init:    zero | optimistic(+1.0) | random(U[0,0.1])
  * eps end:   0.05 (default) | 0.01 (lower) | 0.20 (higher)   [eps_start=1.0, decay 10k]

Self-contained sampler over the shipped `mean` dynamics; behavior mask = eps-greedy and greedy
extraction restricted to Adm(s); target left UNMASKED (this is the paper's "behavior-only" arm).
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


def train(tx, r, d0, adm_list, mask, *, seed, q_init, mask_behavior,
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
            target = reward if sn in TERMS else reward + gamma * Q[sn].max()  # target UNMASKED
            Q[s, a] += alpha * (target - Q[s, a])
            s = sn; steps += 1
    # greedy extraction (behavior arm restricts to admissible)
    if mask_behavior:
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
    print(f"J* = {float(d0 @ V_star):.4f}")

    # one-factor-at-a-time conditions: (label, q_init, eps_end)
    conditions = [
        ("init=zero  eps_end=0.05 (paper)", "zero", 0.05),
        ("init=optimistic eps_end=0.05", "optimistic", 0.05),
        ("init=random eps_end=0.05", "random", 0.05),
        ("init=zero  eps_end=0.01 (low)", "zero", 0.01),
        ("init=zero  eps_end=0.20 (high)", "zero", 0.20),
    ]
    arms = [("vanilla", False), ("behavior_only", True)]

    results = {}
    for label, q_init, eps_end in conditions:
        results[label] = {}
        for arm_name, mb in arms:
            runs = []
            for seed in SEEDS:
                Q, pi = train(tx, r, d0, adm_list, mask, seed=seed, q_init=q_init,
                              mask_behavior=mb, eps_end=eps_end)
                runs.append(evaluate(Q, pi, tx, r, V_star, d0, mask))
            results[label][arm_name] = {k: agg([rr[k] for rr in runs]) for k in runs[0]}
            s = results[label][arm_name]
            print(f"  [{label:>34}] {arm_name:>13} | gap={s['dist_Vstar']['mean']:.4f} "
                  f"value={s['value']['mean']:.3f} unsupp={s['unsupported']['mean']:.3f} "
                  f"leak={s['leakage']['mean']:+.3f}")

    json.dump({"seeds": SEEDS, "num_episodes": NUM_EPISODES, "results": results},
              open(out_dir / "init_exploration_robustness.json", "w"), indent=2)
    print(f"\nSaved -> {out_dir / 'init_exploration_robustness.json'}")


if __name__ == "__main__":
    main()
