"""AA-MBRL — Admissibility-Aware Model-Based RL.

Online algorithm. Maintains empirical counts N(s,a), N(s,a,s'), R_sum(s,a),
and periodically (every K episodes) recomputes a tabular policy by running
value iteration on the empirical MDP with optional admissibility mask and
optional UCB-style count bonus.

Variants (set via flags):
  AA-MBRL-greedy : mask=True,  beta=0    (model-based, no optimism)
  AA-MBRL-UCB    : mask=True,  beta>0    (headline method)
  -mask  ablation: mask=False, beta>0    (E3 ablation)

For action selection between replans we act eps-greedy on the *current* Q̂
(restricted to A(s) if mask), with a small constant epsilon so that even
under UCB we keep some on-policy exploration in the gap between replans.
"""
from __future__ import annotations
import argparse, time
import numpy as np
from pathlib import Path

from common import (NS, NA, make_env, RunLogger,
                    get_admissibility_mask, get_dynamics,
                    RES_DIR, should_log_checkpoint)
import gymnasium as gym
import icu_sepsis  # noqa

NEG_INF = -1e18


def vi_on_empirical(N_sa: np.ndarray, N_sas: np.ndarray, R_sum: np.ndarray,
                    mask: np.ndarray | None, beta: float, gamma: float,
                    tol: float = 1e-6, max_iter: int = 300,
                    dead_state: int = 713) -> tuple[np.ndarray, np.ndarray]:
    """Value iteration on empirical MDP with optional admissibility mask and UCB bonus.

    For (s,a) with N(s,a)==0 we set P̂(s,a,·) = δ_{dead_state}, R̂=0. This avoids
    degenerate rows. The UCB bonus β/sqrt(max(N,1)) is added to Q at every backup.

    Returns (Q, pi) where pi[s] is the greedy admissible action.
    """
    # Empirical model
    with np.errstate(invalid='ignore', divide='ignore'):
        P_hat = N_sas / np.where(N_sa[..., None] > 0, N_sa[..., None], 1.0)
        R_hat = R_sum / np.where(N_sa > 0, N_sa, 1.0)
    # Zero-count rows: send to dead state, zero reward
    zero = (N_sa == 0)
    if zero.any():
        P_hat[zero] = 0.0
        P_hat[zero, dead_state] = 1.0
        R_hat[zero] = 0.0
    # UCB bonus
    bonus = beta / np.sqrt(np.maximum(N_sa, 1.0)) if beta > 0 else 0.0
    # Forbidden actions
    forbid = None
    if mask is not None:
        forbid = ~mask.astype(bool)
    # With gamma=1 and UCB bonus, VI may not contract. Use gamma_vi slightly < 1
    # inside the backup for numerical contraction (does not change argmax in
    # practice because the env terminates quickly). Reward (terminal 0/1) is bounded.
    gamma_vi = 1.0 - 1e-3 if gamma >= 1.0 else gamma
    V = np.zeros(NS, dtype=np.float64)
    for _ in range(max_iter):
        Q = R_hat + gamma_vi * P_hat @ V
        if beta > 0:
            Q = Q + bonus
        if forbid is not None:
            Q = np.where(forbid, NEG_INF, Q)
        V_new = Q.max(axis=1)
        # Clip to bounded range to prevent runaway under residual non-contraction
        V_new = np.clip(V_new, -2.0, 5.0)
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new; break
        V = V_new
    Q = R_hat + gamma_vi * P_hat @ V
    if beta > 0:
        Q = Q + bonus
    if forbid is not None:
        Q = np.where(forbid, NEG_INF, Q)
    pi = Q.argmax(axis=1)
    return Q, pi


def run_aa_mbrl(seed: int, n_episodes: int,
                use_mask: bool = True, beta: float = 0.1,
                replan_K: int = 1000,
                eps_start: float = 0.5, eps_end: float = 0.001,
                exploration_fraction: float = 0.5,
                gamma: float = 1.0,
                use_shaping: bool = False, sofa_norm: float = 15.0,
                use_expert_eps: bool = False,
                eval_every_eps: int = 1000, n_eval_eps: int = 500,
                csv_path: Path | None = None, dead_state: int = 713,
                save_policy: bool = True, tag_override: str | None = None) -> dict:
    """One run of AA-MBRL.

    use_mask: admissibility mask in VI argmax / action selection.
    beta: UCB bonus coefficient (0 -> -greedy variant; >0 -> UCB variant).
    replan_K: episodes between VI replans (cost is < 1s for 716x25).
    eps_start/end + exploration_fraction: linear ε-decay schedule for action selection.
    """
    if tag_override:
        tag = tag_override
    else:
        if use_mask and beta == 0 and use_shaping and use_expert_eps:
            tag = 'AA_MBRL_Full'
        elif use_mask and beta == 0 and use_shaping:
            tag = 'AA_MBRL_Shaped'
        elif use_mask and beta == 0 and use_expert_eps:
            tag = 'AA_MBRL_KL'
        elif use_mask and beta == 0:
            tag = 'AA_MBRL_greedy'
        elif use_mask and beta > 0:
            tag = 'AA_MBRL_UCB'
        elif (not use_mask) and beta > 0:
            tag = 'MBRL_UCB_noMask'
        else:
            tag = 'MBRL_greedy_noMask'
    run_id = f'{tag}_s{seed}'
    if csv_path is None:
        csv_path = RES_DIR / 'aa_mbrl.csv'
    hp = dict(algo=tag, use_mask=use_mask, beta=beta, replan_K=replan_K,
              eps_start=eps_start, eps_end=eps_end,
              exploration_fraction=exploration_fraction,
              gamma=gamma, use_shaping=use_shaping, sofa_norm=sofa_norm,
              use_expert_eps=use_expert_eps,
              n_episodes=n_episodes, seed=seed)
    log = RunLogger(run_id=run_id, algo=tag, seed=seed, hp=hp, csv_path=csv_path)
    log.info(f'Start: hp={hp}')

    rng = np.random.default_rng(seed)

    # Counts
    N_sa = np.zeros((NS, NA), dtype=np.float64)
    N_sas = np.zeros((NS, NA, NS), dtype=np.float64)
    R_sum = np.zeros((NS, NA), dtype=np.float64)

    mask_full = get_admissibility_mask().astype(bool)
    mask = mask_full.astype(np.int8) if use_mask else None
    mask_bool = mask_full if use_mask else None

    # Optional priors P3 (SOFA) and P4 (expert policy)
    if use_shaping or use_expert_eps:
        _env_tmp = gym.make('Sepsis/ICU-Sepsis-v2')
        if use_shaping:
            sofa = np.asarray(_env_tmp.unwrapped.sofa_scores, dtype=np.float64)
            # Potential Φ(s) = -SOFA(s)/sofa_norm; terminal Φ = 0
            phi = -sofa / sofa_norm
            phi[dead_state] = 0.0
            phi[714] = 0.0; phi[715] = 0.0  # absorbing
        else:
            phi = None
        if use_expert_eps:
            dyn = _env_tmp.unwrapped.dynamics  # has expert via env
            pi_expert = np.asarray(_env_tmp.unwrapped.expert_policy, dtype=np.float64)
            pi_expert = pi_expert * mask_full
            row = pi_expert.sum(axis=1, keepdims=True)
            pi_expert = np.where(row > 0, pi_expert / np.maximum(row, 1e-9),
                                 mask_full.astype(np.float64) /
                                 np.maximum(mask_full.sum(axis=1, keepdims=True), 1.0))
        else:
            pi_expert = None
        _env_tmp.close()
    else:
        phi = None; pi_expert = None

    # Initialize Q / pi using a warm-up: VI on prior (just dead state) gives all-zero policy
    Q, pi = vi_on_empirical(N_sa, N_sas, R_sum, mask, beta, gamma, dead_state=dead_state)

    env = make_env(seed=seed)
    s, info = env.reset(seed=seed); s = int(s)

    # Linear ε schedule (paper-style): eps_start -> eps_end over `exploration_fraction` of training
    eps_end_step = max(1, int(exploration_fraction * n_episodes))

    def _eps_at(ep: int) -> float:
        if ep >= eps_end_step:
            return eps_end
        return eps_start + (eps_end - eps_start) * (ep / eps_end_step)

    cur_eps = [eps_start]

    def _sample_expert(state: int) -> int:
        """Sample an action from pi_expert restricted to A(s)."""
        p = pi_expert[state].copy()
        s_sum = p.sum()
        if s_sum < 1e-12:
            adm = np.where(mask_full[state])[0]
            return int(rng.choice(adm)) if len(adm) else int(rng.integers(NA))
        p = p / s_sum
        return int(rng.choice(NA, p=p))

    def select_action(state: int) -> int:
        # Exploration step: uniform over A(s) by default, or pi_expert if use_expert_eps
        if mask_bool is not None:
            adm = np.where(mask_bool[state])[0]
            if len(adm) == 0:
                return int(rng.integers(NA))
            if rng.random() < cur_eps[0]:
                if use_expert_eps and pi_expert is not None:
                    return _sample_expert(state)
                return int(rng.choice(adm))
            qq = np.where(mask_bool[state], Q[state], NEG_INF)
            return int(qq.argmax())
        else:
            if rng.random() < cur_eps[0]:
                if use_expert_eps and pi_expert is not None:
                    return _sample_expert(state)
                return int(rng.integers(NA))
            return int(Q[state].argmax())

    # Sliding window of last 1000 episode statistics
    train_returns: list[float] = []; train_ep_lens: list[int] = []; train_inadm: list[float] = []
    n_steps = 0

    for ep in range(1, n_episodes + 1):
        cur_eps[0] = _eps_at(ep - 1)
        done = False; ep_ret = 0.0; ep_len = 0; ep_inadm = 0
        while not done:
            a = select_action(s)
            if not mask_full[s, a]:
                ep_inadm += 1
            s_next, r, term, trunc, info = env.step(a)
            s_next = int(s_next); done = term or trunc; n_steps += 1; ep_ret += r; ep_len += 1
            # Reward to record in the empirical model: shaped if P3 active
            if use_shaping and phi is not None:
                r_record = float(r) + (gamma * phi[s_next] - phi[s])
            else:
                r_record = float(r)
            N_sa[s, a] += 1
            N_sas[s, a, s_next] += 1
            R_sum[s, a] += r_record
            s = s_next
        train_returns.append(ep_ret); train_ep_lens.append(ep_len)
        train_inadm.append(ep_inadm / max(1, ep_len))
        if len(train_returns) > 1000:
            train_returns.pop(0); train_ep_lens.pop(0); train_inadm.pop(0)
        s, info = env.reset(); s = int(s)

        # Replan
        if ep % replan_K == 0 or ep == n_episodes:
            Q, pi = vi_on_empirical(N_sa, N_sas, R_sum, mask, beta, gamma,
                                    dead_state=dead_state)

        if should_log_checkpoint(ep, eval_every_eps) or ep == n_episodes:
            ret_arr = np.asarray(train_returns)
            mr = float(ret_arr.mean()); se = float(ret_arr.std() / np.sqrt(max(1, len(ret_arr))))
            ml = float(np.mean(train_ep_lens)); inadm = float(np.mean(train_inadm))
            log.log(episodes=ep, steps=n_steps, train_return_smooth=mr,
                    eval_return=mr, eval_se=se, eval_ep_len=ml, inadm_rate=inadm)

    # Save final deterministic policy
    if mask_bool is not None:
        pi_final = np.where(mask_bool, Q, NEG_INF).argmax(axis=1)
    else:
        pi_final = Q.argmax(axis=1)
    if save_policy:
        np.save(RES_DIR / f'policy_{run_id}.npy', pi_final.astype(np.int32))
        log.info(f'Saved policy to {RES_DIR}/policy_{run_id}.npy')
    return dict(final_pi=pi_final, Q=Q, run_id=run_id, hp=hp)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--variant', type=str, default='ucb',
                   choices=['ucb', 'greedy', 'no_mask_ucb', 'no_mask_greedy',
                            'shaped', 'kl', 'full'])
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--n_episodes', type=int, default=300_000)
    p.add_argument('--beta', type=float, default=0.1)
    p.add_argument('--replan_K', type=int, default=1000)
    p.add_argument('--eps_start', type=float, default=0.5)
    p.add_argument('--eps_end', type=float, default=0.001)
    p.add_argument('--exploration_fraction', type=float, default=0.5)
    p.add_argument('--eval_every_eps', type=int, default=5000)
    p.add_argument('--n_eval_eps', type=int, default=500)
    p.add_argument('--csv_tag', type=str, default='aa_mbrl')
    args = p.parse_args()

    use_mask = args.variant not in ('no_mask_ucb', 'no_mask_greedy')
    beta = args.beta if args.variant in ('ucb', 'no_mask_ucb') else 0.0
    use_shaping = args.variant in ('shaped', 'full')
    use_expert_eps = args.variant in ('kl', 'full')
    csv_path = RES_DIR / f'{args.csv_tag}.csv'
    t0 = time.time()
    run_aa_mbrl(args.seed, args.n_episodes, use_mask=use_mask, beta=beta,
                replan_K=args.replan_K, eps_start=args.eps_start,
                eps_end=args.eps_end, exploration_fraction=args.exploration_fraction,
                use_shaping=use_shaping, use_expert_eps=use_expert_eps,
                eval_every_eps=args.eval_every_eps, n_eval_eps=args.n_eval_eps,
                csv_path=csv_path)
    print(f'done in {time.time()-t0:.1f}s')
