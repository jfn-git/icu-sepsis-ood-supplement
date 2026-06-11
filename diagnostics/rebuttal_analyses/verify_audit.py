"""Rebuttal experiment — minimal auditability script (R2 Q5).

Reproduces, from the shipped ICU-Sepsis dynamics, the two facts the paper states:
  (1) Eq.(mean): every inadmissible transition row equals the unweighted mean of the
      admissible rows in that state (to machine precision);
  (2) the optimal value J* = E_{s~d0}[V*(s)] = 0.875 via exact value iteration (gamma=1).

Run: python rebuttal/experiments/verify_audit.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "env_utils.py").exists())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.env_utils import (  # noqa: E402
    compute_Vpi, compute_Vstar, get_dynamics, make_env, N_ACTIONS, N_STATES, TERMINAL_STATES,
)


def main() -> None:
    d = get_dynamics(make_env("mean"))
    tx, r, d0 = d["tx_mat"], d["r_mat"], d["d_0"]
    admissible = d["admissible_actions"]

    # (1) Eq.(mean): inadmissible row == unweighted mean of admissible rows
    max_dev, worst, n_pairs = 0.0, None, 0
    for s in range(N_STATES):
        if s in TERMINAL_STATES:
            continue
        adm = list(admissible[s])
        if not adm:
            continue
        inadm = [a for a in range(N_ACTIONS) if a not in adm]
        if not inadm:
            continue
        mean_row = tx[s, adm, :].mean(axis=0)
        for a in inadm:
            dev = float(np.max(np.abs(tx[s, a, :] - mean_row)))
            n_pairs += 1
            if dev > max_dev:
                max_dev, worst = dev, (s, a)

    # (2) J* via exact value iteration
    _, V_star = compute_Vstar(tx, r, gamma=1.0, tol=1e-12)
    j_star = float(d0 @ V_star)
    # sanity: random and clinician(expert) reference values
    rng = np.random.default_rng(0)
    rand_pi = np.array([int(rng.choice(admissible[s])) if (s not in TERMINAL_STATES and admissible[s]) else 0
                        for s in range(N_STATES)], dtype=np.int64)
    j_rand = float(d0 @ compute_Vpi(rand_pi, tx, r, gamma=1.0, tol=1e-10))
    expert_pi = np.asarray(d["expert_policy"]).argmax(axis=1).astype(np.int64)
    j_expert = float(d0 @ compute_Vpi(expert_pi, tx, r, gamma=1.0, tol=1e-10))

    print("=" * 64)
    print("(1) Eq.(mean): inadmissible row == unweighted admissible mean")
    print(f"    (s, inadmissible a) pairs checked : {n_pairs}")
    print(f"    max |P(.|s,a_inadm) - mean_admissible| = {max_dev:.3e}  at {worst}")
    print(f"    => holds to machine precision: {max_dev < 1e-12}")
    print("-" * 64)
    print("(2) Exact value iteration (gamma=1):")
    print(f"    J*       (optimal)         = {j_star:.4f}")
    print(f"    J_random (admissible rand) = {j_rand:.4f}")
    print(f"    J_expert (clinician)       = {j_expert:.4f}")
    print(f"    => J* reproduces 0.875: {abs(j_star - 0.875) < 5e-4}")
    print("=" * 64)


if __name__ == "__main__":
    main()
