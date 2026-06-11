"""Rebuttal experiment 03 — offline study with a DATA-ESTIMATED admissible set (R2 Q3 / minor3).

The paper's offline `masked` method uses the benchmark's ORACLE admissible set. R2 asks what
happens if the admissible set is estimated from the finite offline dataset instead. The
benchmark itself defines admissibility by a count threshold, so the natural data-driven analog
is a count-threshold mask:  admissible_emp(s,a)  <=>  n_dataset(s,a) >= tau_emp.

We add `masked_emp@tau` methods and compare to `masked` (oracle) and `naive` (mean-impute), all
evaluated EXACTLY against the true dynamics. We also report how well the estimated admissible set
matches the oracle (precision/recall), and the deployed TRULY-unsupported rate (vs the oracle set).

Expectation: because the realistic behavior policy (clinician/expert) rarely takes inadmissible
actions, a count-threshold mask estimated from data excludes them too, recovering most of the
oracle-masking benefit as N grows — i.e. oracle support labels are NOT required for the remedy.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "env_utils.py").exists())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.env_utils import (  # noqa: E402
    admissible_mask_table, compute_Vpi, compute_Vstar, distance_to_optimal,
    get_dynamics, make_env, N_ACTIONS, N_STATES, TERMINAL_STATES,
)

SEEDS = [0, 1, 2, 3, 4]
N_LIST = [1_000, 5_000, 25_000, 100_000]
NMAX = max(N_LIST)
TAUS = [5, 10]          # empirical count thresholds to mirror the benchmark's tau=20-on-cohort
LCB_C = 0.1
NT = np.array([s for s in range(N_STATES) if s not in TERMINAL_STATES], dtype=np.int64)
TERMS = set(TERMINAL_STATES)


def collect(tx, d0, behavior, n_steps, rng):
    S = np.empty(n_steps, np.int32); A = np.empty(n_steps, np.int32); Sn = np.empty(n_steps, np.int32)
    s = int(rng.choice(N_STATES, p=d0))
    for t in range(n_steps):
        a = int(rng.choice(N_ACTIONS, p=behavior[s]))
        sn = int(rng.choice(N_STATES, p=tx[s, a]))
        S[t], A[t], Sn[t] = s, a, sn
        s = int(rng.choice(N_STATES, p=d0)) if sn in TERMS else sn
    return S, A, Sn


def build_model(S, A, Sn, N):
    counts = np.zeros((N_STATES, N_ACTIONS, N_STATES))
    np.add.at(counts, (S[:N], A[:N], Sn[:N]), 1.0)
    n = counts.sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        P_hat = counts / n[:, :, None]
    return n, np.nan_to_num(P_hat)


def naive_impute(P_hat, n):
    P = P_hat.copy(); seen = n > 0
    for s in NT:
        sa = np.flatnonzero(seen[s])
        if len(sa) == 0:
            continue
        mean_row = P_hat[s, sa].mean(axis=0)
        for a in range(N_ACTIONS):
            if not seen[s, a]:
                P[s, a] = mean_row
    return P


def vi(P_hat, r, valid, bonus, gamma=1.0, iters=5000, tol=1e-8):
    V = np.zeros(N_STATES); all_invalid = ~valid.any(axis=1)
    for _ in range(iters):
        Q = np.sum(P_hat * (r + gamma * V[None, None, :]), axis=2) - bonus
        Vn = np.where(valid, Q, -np.inf).max(axis=1); Vn[all_invalid] = 0.0
        if np.max(np.abs(Vn - V)) < tol:
            V = Vn; break
        V = Vn
    Q = np.sum(P_hat * (r + gamma * V[None, None, :]), axis=2) - bonus
    pi = np.where(valid, Q, -np.inf).argmax(axis=1).astype(np.int64); pi[all_invalid] = 0
    return pi, V


def metrics(pi, V_model, tx, r, V_star, d0, oracle_mask):
    V_true = compute_Vpi(pi, tx, r, gamma=1.0, tol=1e-8)
    a = pi[NT]
    return {"overestimation": float(d0 @ V_model - d0 @ V_true),
            "distance_to_Vstar": float(distance_to_optimal(V_true, V_star, d0)),
            "deployed_unsupported": float((~oracle_mask[NT, a]).mean())}


def mask_quality(valid_emp, oracle_mask):
    """precision/recall of the estimated admissible set vs oracle, over non-terminal cells."""
    ve = valid_emp[NT].ravel(); om = oracle_mask[NT].ravel()
    tp = float((ve & om).sum()); fp = float((ve & ~om).sum()); fn = float((~ve & om).sum())
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    return prec, rec


def agg(xs):
    a = np.array(xs, float); return [float(a.mean()), float(a.std())]


def main():
    out_dir = Path(__file__).resolve().parent / "results"; out_dir.mkdir(parents=True, exist_ok=True)
    d = get_dynamics(make_env("mean"))
    tx, r, d0 = d["tx_mat"], d["r_mat"], d["d_0"]
    oracle = admissible_mask_table(d["admissible_actions"])
    _, V_star = compute_Vstar(tx, r, gamma=1.0, tol=1e-9)
    j_star = float(d0 @ V_star); behavior = np.asarray(d["expert_policy"], float)
    print(f"J* = {j_star:.4f}")

    methods = ["naive", "masked_oracle"] + [f"masked_emp@{t}" for t in TAUS]
    MET = ["overestimation", "distance_to_Vstar", "deployed_unsupported"]
    res = {m: {k: {N: [] for N in N_LIST} for k in MET} for m in methods}
    qual = {f"masked_emp@{t}": {N: {"prec": [], "rec": []} for N in N_LIST} for t in TAUS}

    for seed in SEEDS:
        rng = np.random.default_rng(seed); t0 = time.time()
        S, A, Sn = collect(tx, d0, behavior, NMAX, rng)
        for N in N_LIST:
            n, P_hat = build_model(S, A, Sn, N); seen = n > 0
            P_imp = naive_impute(P_hat, n)
            runs = {
                "naive": vi(P_imp, r, np.ones_like(n, bool), np.zeros_like(n)),
                "masked_oracle": vi(P_imp, r, oracle, np.zeros_like(n)),
            }
            for t in TAUS:
                valid_emp = n >= t
                runs[f"masked_emp@{t}"] = vi(P_imp, r, valid_emp, np.zeros_like(n))
                p, rc = mask_quality(valid_emp, oracle)
                qual[f"masked_emp@{t}"][N]["prec"].append(p)
                qual[f"masked_emp@{t}"][N]["rec"].append(rc)
            for m, (pi, Vm) in runs.items():
                mt = metrics(pi, Vm, tx, r, V_star, d0, oracle)
                for k in MET:
                    res[m][k][N].append(mt[k])
        print(f"  seed {seed} done in {time.time()-t0:.0f}s")

    summary = {"j_star": j_star, "N_list": N_LIST, "taus": TAUS, "methods": {}}
    for m in methods:
        summary["methods"][m] = {k: {N: agg(res[m][k][N]) for N in N_LIST} for k in MET}
    summary["empirical_mask_quality_vs_oracle"] = {
        m: {N: {"precision": agg(qual[m][N]["prec"]), "recall": agg(qual[m][N]["rec"])} for N in N_LIST}
        for m in qual}
    json.dump(summary, open(out_dir / "offline_empirical_mask.json", "w"), indent=2)

    print("\n=== deployed TRULY-unsupported rate (vs oracle), mean over seeds ===")
    print(f"{'method':>16} " + " ".join(f"N={N:>6}" for N in N_LIST))
    for m in methods:
        print(f"{m:>16} " + " ".join(f"{res[m]['deployed_unsupported'][N] and np.mean(res[m]['deployed_unsupported'][N]):>8.3f}" for N in N_LIST))
    print("\n=== realized distance-to-V*, mean over seeds ===")
    for m in methods:
        print(f"{m:>16} " + " ".join(f"{np.mean(res[m]['distance_to_Vstar'][N]):>8.4f}" for N in N_LIST))
    print("\n=== overestimation (self-estimate - true), mean over seeds ===")
    for m in methods:
        print(f"{m:>16} " + " ".join(f"{np.mean(res[m]['overestimation'][N]):>+8.4f}" for N in N_LIST))
    print("\n=== empirical-mask precision / recall vs oracle ===")
    for m in qual:
        print(f"  {m}: " + " ".join(
            f"N={N}: P={np.mean(qual[m][N]['prec']):.2f}/R={np.mean(qual[m][N]['rec']):.2f}" for N in N_LIST))
    print(f"\nSaved -> {out_dir / 'offline_empirical_mask.json'}")


if __name__ == "__main__":
    main()
