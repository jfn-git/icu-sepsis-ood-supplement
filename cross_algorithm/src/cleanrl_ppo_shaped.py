"""AA-PPO-Shaped — admissibility mask + potential-based SOFA reward shaping.

Built on top of cleanrl_ppo.run_ppo. Everything is identical to AA-PPO_T
(tabular policy/value, paper Table-11 HP, action mask) EXCEPT the env is wrapped
with SOFAShapingReward, which adds  F(s,s') = γ·Φ(s') - Φ(s)  to the reward
at every step, with  Φ(s) = -SOFA(s)/15  for non-terminal states and Φ = 0 at
the terminal absorbing states. Under Ng, Harada & Russell (1999), this leaves
the optimal policy unchanged while turning the sparse 0/1 terminal reward into
a dense per-step signal that tracks organ-failure progression.

For honest reporting, the CSV records the *unshaped* (raw) episode return —
the shaping is only used to compute gradient updates.
"""
from __future__ import annotations
import argparse, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import gymnasium as gym
import icu_sepsis  # noqa  (registers env)

from common import (NS, NA, RunLogger, get_admissibility_mask,
                    RES_DIR, crossed_milestones)
from env_wrappers import AdmissibleMask, SOFAShapingReward
from cleanrl_ppo import TabularPolicy, compute_gae, NEG_INF_TORCH


def make_env_shaped(seed: int, sofa_array: np.ndarray, sofa_norm: float = 15.0,
                    shaping_coef: float = 1.0):
    e = gym.make('Sepsis/ICU-Sepsis-v2')
    e = AdmissibleMask(e, num_actions=NA)
    e = SOFAShapingReward(e, sofa_array=sofa_array, gamma=1.0,
                          sofa_norm=sofa_norm, shaping_coef=shaping_coef)
    e.reset(seed=seed)
    return e


def collect_rollout_shaped(env, policy, n_steps: int, mask_arr_full,
                           use_mask: bool,
                           s_buf, a_buf, lp_buf, v_buf, r_buf_shaped, d_buf, m_buf,
                           s_state, ep_returns_raw, ep_lens, ep_inadm,
                           n_episodes, n_inadm_steps, n_total_steps, device):
    """Same as cleanrl_ppo.collect_rollout but ep_returns_raw uses info['raw_reward']."""
    cur_s = s_state['s']
    cur_ret_raw = s_state['ret_raw']; cur_len = s_state['len']; cur_inadm = s_state['inadm']
    for t in range(n_steps):
        s_t = torch.tensor([cur_s], dtype=torch.long, device=device)
        m_row = None
        if use_mask:
            m_row = torch.tensor(mask_arr_full[cur_s:cur_s+1], dtype=torch.float32, device=device)
        with torch.no_grad():
            a, lp, _ent, v = policy.act(s_t, m_row)
        a_int = int(a.item())
        if mask_arr_full is not None and mask_arr_full[cur_s, a_int] == 0:
            n_inadm_steps[0] += 1; cur_inadm += 1
        s_next, r_shaped, term, trunc, info = env.step(a_int)
        s_next = int(s_next); done = term or trunc
        s_buf.append(cur_s); a_buf.append(a_int); lp_buf.append(float(lp.item()))
        v_buf.append(float(v.item())); r_buf_shaped.append(float(r_shaped)); d_buf.append(float(done))
        if use_mask:
            m_buf.append(mask_arr_full[cur_s].copy())
        cur_ret_raw += float(info.get('raw_reward', r_shaped)); cur_len += 1
        n_total_steps[0] += 1
        if done:
            ep_returns_raw.append(cur_ret_raw); ep_lens.append(cur_len)
            ep_inadm.append(cur_inadm / max(1, cur_len))
            n_episodes[0] += 1
            cur_ret_raw = 0.0; cur_len = 0; cur_inadm = 0
            cur_s, _info = env.reset()
            cur_s = int(cur_s)
        else:
            cur_s = s_next
    s_state['s'] = cur_s; s_state['ret_raw'] = cur_ret_raw
    s_state['len'] = cur_len; s_state['inadm'] = cur_inadm


def run_ppo_shaped(seed: int, n_episodes: int,
                   sofa_norm: float = 15.0, shaping_coef: float = 1.0,
                   lr: float = 5e-3, n_steps_per_rollout: int = 500,
                   n_minibatches: int = 1, update_epochs: int = 6,
                   gae_lambda: float = 0.4, gamma: float = 1.0,
                   clip_coef: float = 0.5, ent_coef: float = 0.005,
                   vf_coef: float = 0.3, max_grad_norm: float = 0.4,
                   target_kl: float = 0.001, normalize_adv: bool = True,
                   eval_every_eps: int = 1000,
                   csv_path: Path | None = None, device: str = 'cpu') -> dict:
    tag = 'AA_PPO_Shaped'
    run_id = f'{tag}_s{seed}'
    if csv_path is None:
        csv_path = RES_DIR / 'cleanrl_ppo_shaped.csv'
    # Pull SOFA array
    e_tmp = gym.make('Sepsis/ICU-Sepsis-v2')
    sofa_array = np.asarray(e_tmp.unwrapped.sofa_scores, dtype=np.float64)
    e_tmp.close()
    hp = dict(algo=tag, lr=lr, n_steps=n_steps_per_rollout, n_minibatches=n_minibatches,
              update_epochs=update_epochs, gae_lambda=gae_lambda, gamma=gamma,
              clip_coef=clip_coef, ent_coef=ent_coef, vf_coef=vf_coef,
              max_grad_norm=max_grad_norm, target_kl=target_kl,
              normalize_adv=normalize_adv, use_mask=True, seed=seed,
              sofa_norm=sofa_norm, shaping_coef=shaping_coef)
    log = RunLogger(run_id=run_id, algo=tag, seed=seed, hp=hp, csv_path=csv_path)
    log.info(f'Start: hp={hp}')

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    mask_arr_full = get_admissibility_mask().astype(np.int8)
    env = make_env_shaped(seed=seed, sofa_array=sofa_array,
                          sofa_norm=sofa_norm, shaping_coef=shaping_coef)
    s0, _ = env.reset(seed=seed); s0 = int(s0)
    s_state = {'s': s0, 'ret_raw': 0.0, 'len': 0, 'inadm': 0}

    policy = TabularPolicy().to(device)
    opt = optim.Adam(policy.parameters(), lr=lr, eps=1e-5)

    n_episodes_done = [0]; n_inadm_steps = [0]; n_total_steps = [0]
    train_returns: list[float] = []; train_ep_lens: list[int] = []; train_inadm: list[float] = []
    last_eval_at = 0

    while n_episodes_done[0] < n_episodes:
        s_buf, a_buf, lp_buf, v_buf, r_buf_shaped, d_buf, m_buf = [], [], [], [], [], [], []
        ep_returns_raw: list[float] = []; ep_lens: list[int] = []; ep_inadm: list[float] = []
        collect_rollout_shaped(env, policy, n_steps_per_rollout, mask_arr_full, True,
                               s_buf, a_buf, lp_buf, v_buf, r_buf_shaped, d_buf, m_buf,
                               s_state, ep_returns_raw, ep_lens, ep_inadm,
                               n_episodes_done, n_inadm_steps, n_total_steps, device)
        train_returns.extend(ep_returns_raw); train_ep_lens.extend(ep_lens); train_inadm.extend(ep_inadm)
        if len(train_returns) > 1000:
            train_returns = train_returns[-1000:]
            train_ep_lens = train_ep_lens[-1000:]
            train_inadm = train_inadm[-1000:]

        # GAE on shaped rewards
        s_arr = np.asarray(s_buf, dtype=np.int64)
        a_arr = np.asarray(a_buf, dtype=np.int64)
        lp_arr = np.asarray(lp_buf, dtype=np.float32)
        v_arr = np.asarray(v_buf, dtype=np.float32)
        r_arr = np.asarray(r_buf_shaped, dtype=np.float32)
        d_arr = np.asarray(d_buf, dtype=np.float32)
        with torch.no_grad():
            s_last = torch.tensor([s_state['s']], dtype=torch.long, device=device)
            _, v_last = policy(s_last); v_last = float(v_last.item())
        adv, ret = compute_gae(r_arr, v_arr, d_arr, v_last, gamma, gae_lambda)
        if normalize_adv:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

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
                loss = pg_loss + vf_coef * v_loss - ent_coef * ent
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
                    train_return_smooth=mr,
                    eval_return=mr, eval_se=se, eval_ep_len=ml, inadm_rate=inadm)

    # Final policy save
    with torch.no_grad():
        all_logits = policy.logits_table.clone()
        m_t = torch.tensor(mask_arr_full, dtype=torch.float32, device=device)
        all_logits = torch.where(m_t.bool(), all_logits,
                                 torch.full_like(all_logits, NEG_INF_TORCH))
        pi_arr = all_logits.argmax(dim=1).cpu().numpy()
    np.save(RES_DIR / f'policy_{run_id}.npy', pi_arr.astype(np.int32))
    log.info(f'Saved policy. raw-reward train rate at end: {np.mean(train_returns):.4f}')
    return dict(final_pi=pi_arr, run_id=run_id, hp=hp)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--n_episodes', type=int, default=300_000)
    p.add_argument('--sofa_norm', type=float, default=15.0)
    p.add_argument('--shaping_coef', type=float, default=1.0)
    p.add_argument('--eval_every_eps', type=int, default=1000)
    p.add_argument('--csv_tag', type=str, default='cleanrl_ppo_shaped')
    args = p.parse_args()
    csv_path = RES_DIR / f'{args.csv_tag}.csv'
    t0 = time.time()
    run_ppo_shaped(args.seed, args.n_episodes,
                   sofa_norm=args.sofa_norm, shaping_coef=args.shaping_coef,
                   eval_every_eps=args.eval_every_eps, csv_path=csv_path)
    print(f'done in {time.time()-t0:.1f}s')
