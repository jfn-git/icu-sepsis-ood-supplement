"""Tabular online RL — Q-Learning, Sarsa, and their admissibility-aware variants.

Paper Table-11 best HP (Appendix D.2 of Choudhary et al., 2024):
  Q-Learning : lr=0.0025, eps_start=1.0, eps_end=0.001, exploration_fraction=0.1
  Sarsa      : lr=0.0025, eps_start=1.0, eps_end=0.001, exploration_fraction=0.25
  gamma      : 1.0 (both)
  buffer/batch = 1, lookup table updated every step.

Admissibility-aware variants (ours, AA-*):
  Action selection: argmax / random pick is restricted to A(s).
  TD target:        max_{a' in A(s')} Q(s', a')  (or, for Sarsa, Q(s', a') with a' sampled from epsilon-greedy over A(s')).

The non-AA variants do not use the mask anywhere; they argmax over the full 25
actions. The env auto-maps inadmissible actions to a uniform draw over admissible
ones, so non-AA variants do learn *something*, just inefficiently.
"""
from __future__ import annotations
import argparse, time, json
import numpy as np
from pathlib import Path

from common import (NS, NA, make_env, RunLogger,
                    get_admissibility_mask, RES_DIR, should_log_checkpoint)

NEG_INF = -1e18


def _eps_schedule(t: int, total: int, eps_start: float, eps_end: float, frac: float) -> float:
    """Linear decay from eps_start to eps_end over the first `frac` of total."""
    end_step = max(1, int(frac * total))
    if t >= end_step:
        return eps_end
    return eps_start + (eps_end - eps_start) * (t / end_step)


def _greedy_policy(Q: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Greedy policy from Q. If mask is provided, argmax is restricted to admissible."""
    if mask is None:
        return Q.argmax(axis=1)
    Qm = np.where(mask.astype(bool), Q, NEG_INF)
    return Qm.argmax(axis=1)


def run_q_or_sarsa(algo: str, seed: int, n_episodes: int,
                   eval_every_eps: int = 1000, n_eval_eps: int = 500,
                   csv_path: Path | None = None, use_mask: bool = False,
                   lr: float = 0.0025, gamma: float = 1.0,
                   eps_start: float = 1.0, eps_end: float = 0.001,
                   exploration_fraction: float | None = None,
                   save_policy: bool = True) -> dict:
    """
    algo: 'q' (Q-Learning, off-policy TD target = max) or
          's' (Sarsa, on-policy TD target uses next ε-greedy action).
    use_mask: if True, this is the AA variant.

    Returns dict with final eval + path to saved policy npy.
    """
    if exploration_fraction is None:
        exploration_fraction = 0.10 if algo == 'q' else 0.25

    tag = ('AA_' if use_mask else '') + ('QLearning' if algo == 'q' else 'Sarsa')
    run_id = f'{tag}_s{seed}'
    if csv_path is None:
        csv_path = RES_DIR / 'aa_tabular.csv'
    hp = dict(algo=tag, lr=lr, gamma=gamma, eps_start=eps_start, eps_end=eps_end,
              exploration_fraction=exploration_fraction, n_episodes=n_episodes,
              use_mask=use_mask, seed=seed)
    log = RunLogger(run_id=run_id, algo=tag, seed=seed, hp=hp, csv_path=csv_path)
    log.info(f'Start: hp={hp}')

    rng = np.random.default_rng(seed)
    Q = np.zeros((NS, NA), dtype=np.float64)
    mask_full = get_admissibility_mask().astype(bool)  # always load for diagnostics
    mask = mask_full.astype(np.int8) if use_mask else None
    mask_bool = mask_full if use_mask else None        # used in select_action

    env = make_env(seed=seed)
    s, info = env.reset(seed=seed)
    s = int(s)

    def select_action(state: int, eps: float) -> int:
        if mask_bool is not None:
            adm = np.where(mask_bool[state])[0]
            if len(adm) == 0:  # safety
                return int(rng.integers(NA))
            if rng.random() < eps:
                return int(rng.choice(adm))
            # Greedy over admissible
            q_state = np.where(mask_bool[state], Q[state], NEG_INF)
            return int(q_state.argmax())
        else:
            if rng.random() < eps:
                return int(rng.integers(NA))
            return int(Q[state].argmax())

    # Sliding window of last 1000 episode statistics (paper's reporting protocol)
    train_returns: list[float] = []
    train_ep_lens: list[int] = []
    train_inadm: list[float] = []
    n_steps = 0
    ep_ret = 0.0; ep_len = 0; ep_inadm = 0
    eps_t = eps_start

    # For Sarsa we need next action chosen by same policy
    if algo == 's':
        eps_t = _eps_schedule(0, n_episodes, eps_start, eps_end, exploration_fraction)
        a = select_action(s, eps_t)

    def _record_ep(ret: float, length: int, inadm_count: int):
        train_returns.append(ret); train_ep_lens.append(length)
        train_inadm.append(inadm_count / max(1, length))
        if len(train_returns) > 1000:
            train_returns.pop(0); train_ep_lens.pop(0); train_inadm.pop(0)

    for ep in range(1, n_episodes + 1):
        eps_t = _eps_schedule(ep - 1, n_episodes, eps_start, eps_end, exploration_fraction)
        if algo == 'q':
            done = False; ep_ret = 0.0; ep_len = 0; ep_inadm = 0
            while not done:
                a = select_action(s, eps_t)
                if not mask_full[s, a]:
                    ep_inadm += 1
                s_next, r, term, trunc, info = env.step(a)
                s_next = int(s_next); done = term or trunc; n_steps += 1; ep_ret += r; ep_len += 1
                if done:
                    target = r
                else:
                    if mask_bool is not None:
                        adm = np.where(mask_bool[s_next])[0]
                        max_q = Q[s_next, adm].max() if len(adm) > 0 else 0.0
                    else:
                        max_q = Q[s_next].max()
                    target = r + gamma * max_q
                Q[s, a] += lr * (target - Q[s, a])
                s = s_next
            _record_ep(ep_ret, ep_len, ep_inadm)
            s, info = env.reset(); s = int(s)
        else:  # sarsa
            done = False; ep_ret = 0.0; ep_len = 0; ep_inadm = 0
            while not done:
                if not mask_full[s, a]:
                    ep_inadm += 1
                s_next, r, term, trunc, info = env.step(a)
                s_next = int(s_next); done = term or trunc; n_steps += 1; ep_ret += r; ep_len += 1
                if done:
                    Q[s, a] += lr * (r - Q[s, a])
                    s = s_next
                    break
                a_next = select_action(s_next, eps_t)
                target = r + gamma * Q[s_next, a_next]
                Q[s, a] += lr * (target - Q[s, a])
                s, a = s_next, a_next
            _record_ep(ep_ret, ep_len, ep_inadm)
            s, info = env.reset(); s = int(s)
            a = select_action(s, eps_t)

        if should_log_checkpoint(ep, eval_every_eps) or ep == n_episodes:
            ret_arr = np.asarray(train_returns)
            mr = float(ret_arr.mean()); se = float(ret_arr.std() / np.sqrt(max(1, len(ret_arr))))
            ml = float(np.mean(train_ep_lens)); inadm = float(np.mean(train_inadm))
            log.log(episodes=ep, steps=n_steps, train_return_smooth=mr,
                    eval_return=mr, eval_se=se, eval_ep_len=ml, inadm_rate=inadm)

    # Save final policy as deterministic
    pi_arr = _greedy_policy(Q, mask)
    if save_policy:
        pol_path = RES_DIR / f'policy_{run_id}.npy'
        np.save(pol_path, pi_arr.astype(np.int32))
        log.info(f'Saved policy to {pol_path}')
    return dict(final_pi=pi_arr, Q=Q, run_id=run_id, hp=hp)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--algo', type=str, required=True, choices=['q', 's'])
    p.add_argument('--mask', action='store_true', help='Use admissibility mask (AA variant)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--n_episodes', type=int, default=300_000)
    p.add_argument('--eval_every_eps', type=int, default=1000)
    p.add_argument('--n_eval_eps', type=int, default=500)  # unused (kept for compat)
    p.add_argument('--csv_tag', type=str, default='aa_tabular')
    args = p.parse_args()
    csv_path = RES_DIR / f'{args.csv_tag}.csv'
    t0 = time.time()
    run_q_or_sarsa(args.algo, args.seed, args.n_episodes,
                   eval_every_eps=args.eval_every_eps, n_eval_eps=args.n_eval_eps,
                   csv_path=csv_path, use_mask=args.mask)
    print(f'done in {time.time()-t0:.1f}s')
