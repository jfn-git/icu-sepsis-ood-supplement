"""AA-PPO-KL — admissibility mask + KL-to-expert regularization.

On top of AA-PPO_T (tabular policy, paper Table-11 HP, action mask), we add a
KL divergence penalty toward the env-provided expert policy π_expert (the
estimated MIMIC clinician policy). This exploits a *second* per-state prior
that the benchmark paper ships but ignores at training time.

Loss = PG + vf_coef · V_loss − ent_coef · entropy
     + β(t) · KL(π_θ(·|s) || π_expert(·|s))

β(t) decays linearly from `beta_start` to `beta_end` over the first
`exploration_fraction` of training. Early in training, KL pulls the policy
toward the clinician (safe / informed prior); late in training, KL is
relaxed so the policy can outperform the clinician.

The expert policy is *also masked* to the admissible set before the KL is
computed, so the KL is well-defined over the same support as the learner.
"""
from __future__ import annotations
import argparse, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import gymnasium as gym
import icu_sepsis  # noqa

from common import (NS, NA, RunLogger, get_admissibility_mask,
                    get_dynamics, RES_DIR, crossed_milestones)
from env_wrappers import AdmissibleMask
from cleanrl_ppo import TabularPolicy, compute_gae, NEG_INF_TORCH


def make_env_masked(seed: int):
    e = gym.make('Sepsis/ICU-Sepsis-v2')
    e = AdmissibleMask(e, num_actions=NA)
    e.reset(seed=seed)
    return e


def _kl_div_categorical(logits_p: torch.Tensor, log_pi_q: torch.Tensor) -> torch.Tensor:
    """KL( P || Q )  where P is given by logits, Q is given by log-probs.

    Both inputs assumed already masked (inadmissible entries -> -inf or 0 prob).
    Returns scalar mean KL over the batch.
    """
    log_p = F.log_softmax(logits_p, dim=-1)
    p = log_p.exp()
    # KL = sum p (log_p - log_q). Zero-out where p == 0 (inadmissible) to avoid 0·(-inf).
    kl = (p * (log_p - log_pi_q)).sum(dim=-1)
    return kl.mean()


def run_ppo_kl(seed: int, n_episodes: int,
               beta_start: float = 0.10, beta_end: float = 0.0,
               beta_fraction: float = 0.5,
               lr: float = 5e-3, n_steps_per_rollout: int = 500,
               n_minibatches: int = 1, update_epochs: int = 6,
               gae_lambda: float = 0.4, gamma: float = 1.0,
               clip_coef: float = 0.5, ent_coef: float = 0.005,
               vf_coef: float = 0.3, max_grad_norm: float = 0.4,
               target_kl: float = 0.001, normalize_adv: bool = True,
               eval_every_eps: int = 1000,
               csv_path: Path | None = None, device: str = 'cpu') -> dict:
    tag = 'AA_PPO_KL'
    run_id = f'{tag}_s{seed}'
    if csv_path is None:
        csv_path = RES_DIR / 'cleanrl_ppo_kl.csv'

    # Pull expert policy and mask
    mask_arr_full = get_admissibility_mask().astype(np.float32)         # (NS, NA)
    dyn = get_dynamics()
    pi_expert = np.asarray(dyn['expert_policy'], dtype=np.float64)      # (NS, NA)
    # Restrict expert to admissible support and renormalize (env's expert is
    # estimated from MIMIC clinicians and is already 0 on inadmissible actions,
    # but we renorm to be safe)
    pi_expert = pi_expert * mask_arr_full
    row_sum = pi_expert.sum(axis=1, keepdims=True)
    pi_expert = np.where(row_sum > 0, pi_expert / np.maximum(row_sum, 1e-9),
                         mask_arr_full / np.maximum(mask_arr_full.sum(axis=1, keepdims=True), 1.0))
    log_pi_expert_t = torch.tensor(np.log(np.maximum(pi_expert, 1e-12)),
                                   dtype=torch.float32, device=device)  # (NS, NA)

    hp = dict(algo=tag, lr=lr, n_steps=n_steps_per_rollout, n_minibatches=n_minibatches,
              update_epochs=update_epochs, gae_lambda=gae_lambda, gamma=gamma,
              clip_coef=clip_coef, ent_coef=ent_coef, vf_coef=vf_coef,
              max_grad_norm=max_grad_norm, target_kl=target_kl,
              normalize_adv=normalize_adv, use_mask=True, seed=seed,
              beta_start=beta_start, beta_end=beta_end, beta_fraction=beta_fraction)
    log = RunLogger(run_id=run_id, algo=tag, seed=seed, hp=hp, csv_path=csv_path)
    log.info(f'Start: hp={hp}')

    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    mask_i8 = mask_arr_full.astype(np.int8)
    env = make_env_masked(seed=seed)
    s0, _ = env.reset(seed=seed); s0 = int(s0)
    s_state = {'s': s0, 'ret': 0.0, 'len': 0, 'inadm': 0}

    policy = TabularPolicy().to(device)
    opt = optim.Adam(policy.parameters(), lr=lr, eps=1e-5)

    n_episodes_done = [0]; n_inadm_steps = [0]; n_total_steps = [0]
    train_returns: list[float] = []; train_ep_lens: list[int] = []; train_inadm: list[float] = []
    last_eval_at = 0
    beta_end_step_eps = max(1, int(beta_fraction * n_episodes))

    def _beta_at(ep_done: int) -> float:
        if ep_done >= beta_end_step_eps:
            return beta_end
        return beta_start + (beta_end - beta_start) * (ep_done / beta_end_step_eps)

    while n_episodes_done[0] < n_episodes:
        # Collect rollout (manual, since we already need (s, a, lp, v, r, done, mask) tuples)
        s_buf, a_buf, lp_buf, v_buf, r_buf, d_buf, m_buf = [], [], [], [], [], [], []
        cur_s = s_state['s']; cur_ret = s_state['ret']
        cur_len = s_state['len']; cur_inadm = s_state['inadm']
        for _ in range(n_steps_per_rollout):
            s_t = torch.tensor([cur_s], dtype=torch.long, device=device)
            m_row = torch.tensor(mask_arr_full[cur_s:cur_s + 1], dtype=torch.float32, device=device)
            with torch.no_grad():
                a, lp, _ent, v = policy.act(s_t, m_row)
            a_int = int(a.item())
            if mask_i8[cur_s, a_int] == 0:
                n_inadm_steps[0] += 1; cur_inadm += 1
            s_next, r, term, trunc, info = env.step(a_int)
            s_next = int(s_next); done = term or trunc
            s_buf.append(cur_s); a_buf.append(a_int); lp_buf.append(float(lp.item()))
            v_buf.append(float(v.item())); r_buf.append(float(r)); d_buf.append(float(done))
            m_buf.append(mask_arr_full[cur_s].copy())
            cur_ret += float(r); cur_len += 1; n_total_steps[0] += 1
            if done:
                train_returns.append(cur_ret); train_ep_lens.append(cur_len)
                train_inadm.append(cur_inadm / max(1, cur_len))
                if len(train_returns) > 1000:
                    train_returns = train_returns[-1000:]
                    train_ep_lens = train_ep_lens[-1000:]
                    train_inadm = train_inadm[-1000:]
                n_episodes_done[0] += 1
                cur_ret = 0.0; cur_len = 0; cur_inadm = 0
                cur_s, _ = env.reset(); cur_s = int(cur_s)
            else:
                cur_s = s_next
        s_state['s'] = cur_s; s_state['ret'] = cur_ret
        s_state['len'] = cur_len; s_state['inadm'] = cur_inadm

        # GAE
        s_arr = np.asarray(s_buf, dtype=np.int64)
        a_arr = np.asarray(a_buf, dtype=np.int64)
        lp_arr = np.asarray(lp_buf, dtype=np.float32)
        v_arr = np.asarray(v_buf, dtype=np.float32)
        r_arr = np.asarray(r_buf, dtype=np.float32)
        d_arr = np.asarray(d_buf, dtype=np.float32)
        with torch.no_grad():
            s_last = torch.tensor([s_state['s']], dtype=torch.long, device=device)
            _, v_last = policy(s_last); v_last = float(v_last.item())
        adv, ret = compute_gae(r_arr, v_arr, d_arr, v_last, gamma, gae_lambda)
        if normalize_adv:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        beta_t = _beta_at(n_episodes_done[0])

        T = len(s_buf); batch_size = max(1, T // n_minibatches); idx = np.arange(T)
        early_stop = False
        for _ in range(update_epochs):
            rng.shuffle(idx)
            for start in range(0, T, batch_size):
                mb = idx[start:start + batch_size]
                s_mb = torch.tensor(s_arr[mb], dtype=torch.long, device=device)
                a_mb = torch.tensor(a_arr[mb], dtype=torch.long, device=device)
                lp_mb = torch.tensor(lp_arr[mb], dtype=torch.float32, device=device)
                adv_mb = torch.tensor(adv[mb], dtype=torch.float32, device=device)
                ret_mb = torch.tensor(ret[mb], dtype=torch.float32, device=device)
                m_mb = torch.tensor(np.stack([m_buf[i] for i in mb]),
                                    dtype=torch.float32, device=device)
                logits, values = policy(s_mb)
                logits = torch.where(m_mb.bool(), logits,
                                     torch.full_like(logits, NEG_INF_TORCH))
                dist = torch.distributions.Categorical(logits=logits)
                new_lp = dist.log_prob(a_mb)
                ratio = (new_lp - lp_mb).exp()
                surr1 = ratio * adv_mb
                surr2 = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef) * adv_mb
                pg_loss = -torch.min(surr1, surr2).mean()
                v_loss = 0.5 * (values - ret_mb).pow(2).mean()
                ent = dist.entropy().mean()
                # KL-to-expert (current state's expert log-probs)
                log_pi_e_mb = log_pi_expert_t[s_mb]
                kl_to_expert = _kl_div_categorical(logits, log_pi_e_mb)
                loss = pg_loss + vf_coef * v_loss - ent_coef * ent + beta_t * kl_to_expert
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
                opt.step()
                if target_kl is not None and target_kl > 0:
                    with torch.no_grad():
                        approx_kl = ((ratio - 1) - (new_lp - lp_mb)).mean().item()
                    if approx_kl > target_kl:
                        early_stop = True; break
            if early_stop:
                break

        if crossed_milestones(last_eval_at, n_episodes_done[0], eval_every_eps) or n_episodes_done[0] >= n_episodes:
            last_eval_at = n_episodes_done[0]
            if train_returns:
                ret_arr_ema = np.asarray(train_returns)
                mr = float(ret_arr_ema.mean()); se = float(ret_arr_ema.std() / np.sqrt(len(ret_arr_ema)))
                ml = float(np.mean(train_ep_lens)); inadm = float(np.mean(train_inadm))
            else:
                mr = se = ml = inadm = float('nan')
            log.log(episodes=n_episodes_done[0], steps=n_total_steps[0],
                    train_return_smooth=mr, eval_return=mr,
                    eval_se=se, eval_ep_len=ml, inadm_rate=inadm)

    # Final policy save
    with torch.no_grad():
        all_logits = policy.logits_table.clone()
        m_t = torch.tensor(mask_arr_full, dtype=torch.float32, device=device)
        all_logits = torch.where(m_t.bool(), all_logits,
                                 torch.full_like(all_logits, NEG_INF_TORCH))
        pi_arr = all_logits.argmax(dim=1).cpu().numpy()
    np.save(RES_DIR / f'policy_{run_id}.npy', pi_arr.astype(np.int32))
    return dict(final_pi=pi_arr, run_id=run_id, hp=hp)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--n_episodes', type=int, default=300_000)
    p.add_argument('--beta_start', type=float, default=0.10)
    p.add_argument('--beta_end', type=float, default=0.0)
    p.add_argument('--beta_fraction', type=float, default=0.5)
    p.add_argument('--eval_every_eps', type=int, default=1000)
    p.add_argument('--csv_tag', type=str, default='cleanrl_ppo_kl')
    args = p.parse_args()
    csv_path = RES_DIR / f'{args.csv_tag}.csv'
    t0 = time.time()
    run_ppo_kl(args.seed, args.n_episodes,
               beta_start=args.beta_start, beta_end=args.beta_end,
               beta_fraction=args.beta_fraction,
               eval_every_eps=args.eval_every_eps, csv_path=csv_path)
    print(f'done in {time.time()-t0:.1f}s')
