"""Shared utilities for online ICU-Sepsis experiments.

- make_env(seed): builds gym env with AdmissibleMask wrapper (info['admissible_actions']
  is always present; we also wrap to provide action_masks()).
- RunLogger: appends one row per checkpoint to a per-run CSV; also writes a header
  the first time. Schema documented below.
- eval_policy_fn: deterministic Monte-Carlo evaluation of a policy callable.
- get_dynamics(): pulls the true tx_mat, r_mat, expert_policy, sofa, d0 from env.
- value_iteration(): exact VI on a (tx, r) MDP — used only to compute the
  optimal reference value (0.88).

CSV schema (one row per checkpoint):
    run_id, algo, seed, episodes, steps,
    train_return_smooth, eval_return, eval_se, eval_ep_len,
    inadm_rate, wall_s, hp_json

`run_id` is unique per run (e.g. "aa_mbrl_ucb_s0"). `algo` is the bare method
name. `hp_json` is the json-serialised hyperparameter dict for that run; it is
written once (first row) and then left empty to keep the file small.
"""
from __future__ import annotations
import csv, json, time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Optional
import numpy as np

import gymnasium as gym
import icu_sepsis  # noqa: F401  (registers env)

from env_wrappers import AdmissibleMask

ROOT = Path(__file__).resolve().parent          # src/
REPO = ROOT.parent                              # repo root
LOG_DIR     = REPO / 'logs';            LOG_DIR.mkdir(exist_ok=True)
RAW_DIR     = REPO / 'data' / 'raw';     RAW_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_DIR = REPO / 'data' / 'summary'; SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR     = REPO / 'data' / 'figures'; FIG_DIR.mkdir(parents=True, exist_ok=True)
# Training scripts (cleanrl_*.py, aa_*.py) write per-run CSVs and saved
# policies into RAW_DIR; analyze.py reads from RAW_DIR and writes
# aggregated tables to SUMMARY_DIR / figures to FIG_DIR.
RES_DIR = RAW_DIR

NS = 716
NA = 25


def make_env(seed: int = 0):
    """Returns a single env. Discrete obs (int 0..715), info has admissible_actions."""
    e = gym.make('Sepsis/ICU-Sepsis-v2')
    e = AdmissibleMask(e, num_actions=NA)
    e.reset(seed=seed)
    return e


def get_dynamics():
    """Pull the true MDP arrays from the env. Used for VI reference and SOFA bucketing."""
    e = gym.make('Sepsis/ICU-Sepsis-v2')
    dyn = e.unwrapped.dynamics
    meta = e.unwrapped.env_metadata
    return dict(
        tx_mat=np.asarray(dyn['tx_mat'], dtype=np.float64),  # (NS, NA, NS)
        r_mat=np.asarray(dyn['r_mat'], dtype=np.float64),    # (NS, NA, NS)
        d0=np.asarray(dyn['d_0'], dtype=np.float64),
        expert_policy=np.asarray(e.unwrapped.expert_policy, dtype=np.float64),
        meta=meta,
    )


def value_iteration(tx, r, gamma: float = 1.0, tol: float = 1e-10, max_iter: int = 5000):
    """Exact VI on a known (tx, r) MDP. Returns optimal policy + V*."""
    NSx, NAx, _ = tx.shape
    R_sa = (tx * r).sum(axis=2)
    V = np.zeros(NSx)
    for _ in range(max_iter):
        Q = R_sa + gamma * tx @ V
        V_new = Q.max(axis=1)
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            break
        V = V_new
    Q = R_sa + gamma * tx @ V
    pi = Q.argmax(axis=1)
    return pi, V, Q


def should_log_checkpoint(ep: int, eval_every_eps: int) -> bool:
    """Used by tabular methods that tick episodes by 1.
    Log every `eval_every_eps` from ep=eval_every_eps onwards.
    (Early ep < 1000 windows are too noisy for ICU-Sepsis 0/1 rewards.)"""
    if ep >= eval_every_eps and ep % eval_every_eps == 0:
        return True
    return False


def crossed_milestones(prev: int, cur: int, eval_every_eps: int) -> bool:
    """True if a regular checkpoint was crossed between prev and cur (PPO uses this)."""
    if cur < prev:
        return False
    if eval_every_eps > 0 and (cur // eval_every_eps) > (prev // eval_every_eps) and cur >= eval_every_eps:
        return True
    return False


def get_admissibility_mask() -> np.ndarray:
    """Pull the full (NS, NA) {0,1} admissibility mask directly from the env package.

    The env stores per-state admissible action lists at env.unwrapped._admissible_actions.
    Avg admissible per state is ~3.23 (max 25 for the 3 terminal-ish states).
    """
    e = gym.make('Sepsis/ICU-Sepsis-v2')
    adm = e.unwrapped._admissible_actions
    m = np.zeros((NS, NA), dtype=np.int8)
    for s, acts in enumerate(adm):
        m[s, np.asarray(acts, dtype=int)] = 1
    return m


# -----------------------------
# Eval helper for policy callable / np policy array
# -----------------------------
def eval_policy_callable(policy_fn: Callable[[int], int],
                         n_eps: int = 500, seed_start: int = 100_000):
    """policy_fn(s) -> action. Returns mean_return, se, mean_ep_len, inadm_rate."""
    e = make_env(seed=seed_start)
    rets, lens, inadm = [], [], []
    for k in range(n_eps):
        obs, info = e.reset(seed=seed_start + k); done = False; tot = 0.0; t = 0
        while not done:
            a = int(policy_fn(int(obs)))
            obs, r, term, trunc, info = e.step(a); tot += r; t += 1; done = term or trunc
        rets.append(tot); lens.append(t); inadm.append(info.get('inadmissible_rate', 0.0))
    rets = np.asarray(rets); lens = np.asarray(lens); inadm = np.asarray(inadm)
    return rets.mean(), rets.std() / np.sqrt(len(rets)), lens.mean(), inadm.mean()


# -----------------------------
# Logger
# -----------------------------
@dataclass
class RunLogger:
    run_id: str
    algo: str
    seed: int
    hp: dict
    csv_path: Path
    log_path: Optional[Path] = None
    _t0: float = field(default_factory=time.time)
    _wrote_header: bool = False
    _wrote_hp: bool = False

    def __post_init__(self):
        # Internal log file disabled: nohup redirect already captures stdout.
        # Set log_path to None to skip writes (avoids duplicate per-run logs).
        self.log_path = None
        if self.csv_path.exists() and self.csv_path.stat().st_size > 0:
            self._wrote_header = True

    def log(self, episodes: int, steps: int,
            train_return_smooth: float,
            eval_return: float, eval_se: float, eval_ep_len: float,
            inadm_rate: float):
        wall_s = time.time() - self._t0
        row = [self.run_id, self.algo, self.seed, episodes, steps,
               f'{train_return_smooth:.4f}', f'{eval_return:.4f}', f'{eval_se:.4f}',
               f'{eval_ep_len:.2f}', f'{inadm_rate:.4f}', f'{wall_s:.1f}',
               json.dumps(self.hp) if not self._wrote_hp else '']
        with open(self.csv_path, 'a', newline='') as f:
            w = csv.writer(f)
            if not self._wrote_header:
                w.writerow(['run_id', 'algo', 'seed', 'episodes', 'steps',
                            'train_return_smooth', 'eval_return', 'eval_se',
                            'eval_ep_len', 'inadm_rate', 'wall_s', 'hp_json'])
                self._wrote_header = True
            w.writerow(row)
            self._wrote_hp = True
        # Console / text log
        line = (f'[{self.run_id}] ep={episodes:7d} step={steps:9d}  '
                f'trainEMA={train_return_smooth:.4f}  '
                f'eval={eval_return:.4f}±{eval_se:.4f}  '
                f'len={eval_ep_len:.2f}  inadm={inadm_rate:.4f}  ({wall_s:.0f}s)')
        print(line, flush=True)
        if self.log_path is not None:
            with open(self.log_path, 'a') as f:
                f.write(line + '\n')

    def info(self, msg: str):
        line = f'[{self.run_id}] {msg}'
        print(line, flush=True)
        if self.log_path is not None:
            with open(self.log_path, 'a') as f:
                f.write(line + '\n')
