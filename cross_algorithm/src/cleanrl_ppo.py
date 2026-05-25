"""CleanRL-style tabular PPO with paper Table-11 hyperparameters.

Faithful to Choudhary et al. (2024) Appendix D.2 PPO row:
  lr=0.005, n_steps=500, n_minibatches=1, GAE λ=0.4, update epochs=6,
  normalize_adv=True, clip=0.5, no value clip, entropy_coef=0.005,
  value_coef=0.3, max_grad_norm=0.4, target_kl=0.001, γ=1.0.

Representation: one-hot 716-d input → linear policy / value heads.
This is mathematically equivalent to a tabular policy (716 × 25 logits) and a
tabular value table (716 values), matching the paper's "We use tabular
representations" statement.

Optionally: action mask (`--mask`) restricts policy logits to admissible
actions; this is the AA-PPO variant.
"""
from __future__ import annotations
import argparse, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from common import (NS, NA, make_env, RunLogger,
                    get_admissibility_mask, RES_DIR, crossed_milestones)

NEG_INF_TORCH = -1e8


class TabularPolicy(nn.Module):
    def __init__(self, num_states: int = NS, num_actions: int = NA):
        super().__init__()
        # one-hot input -> linear. Equivalent to a logit table.
        self.logits_table = nn.Parameter(torch.zeros(num_states, num_actions))
        self.value_table = nn.Parameter(torch.zeros(num_states))

    def forward(self, s_idx: torch.Tensor):
        logits = self.logits_table[s_idx]      # (B, NA)
        values = self.value_table[s_idx]       # (B,)
        return logits, values

    def act(self, s_idx: torch.Tensor, mask: torch.Tensor | None = None):
        logits, values = self.forward(s_idx)
        if mask is not None:
            logits = torch.where(mask.bool(), logits, torch.full_like(logits, NEG_INF_TORCH))
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample()
        return a, dist.log_prob(a), dist.entropy(), values


def collect_rollout(env, policy, n_steps: int, mask_arr_full: np.ndarray | None,
                    use_mask: bool,
                    s_buf, a_buf, lp_buf, v_buf, r_buf, d_buf, m_buf,
                    s_state, ep_returns, ep_lens, ep_inadm,
                    n_episodes, n_inadm_steps, n_total_steps, device):
    """Collect one rollout of n_steps interactions; episodes ending mid-rollout are recorded."""
    cur_s = s_state['s']
    cur_ret = s_state['ret']; cur_len = s_state['len']; cur_inadm = s_state['inadm']
    for t in range(n_steps):
        s_t = torch.tensor([cur_s], dtype=torch.long, device=device)
        m_row = None
        if use_mask:
            m_row = torch.tensor(mask_arr_full[cur_s:cur_s+1], dtype=torch.float32, device=device)
        with torch.no_grad():
            a, lp, _ent, v = policy.act(s_t, m_row)
        a_int = int(a.item())
        inadm_step = 0
        if mask_arr_full is not None and mask_arr_full[cur_s, a_int] == 0:
            n_inadm_steps[0] += 1; inadm_step = 1
        cur_inadm += inadm_step
        s_next, r, term, trunc, info = env.step(a_int)
        s_next = int(s_next); done = term or trunc
        s_buf.append(cur_s); a_buf.append(a_int); lp_buf.append(float(lp.item()))
        v_buf.append(float(v.item())); r_buf.append(float(r)); d_buf.append(float(done))
        if use_mask:
            m_buf.append(mask_arr_full[cur_s].copy())
        cur_ret += r; cur_len += 1
        n_total_steps[0] += 1
        if done:
            ep_returns.append(cur_ret); ep_lens.append(cur_len)
            ep_inadm.append(cur_inadm / max(1, cur_len))
            n_episodes[0] += 1
            cur_ret = 0.0; cur_len = 0; cur_inadm = 0
            cur_s, _info = env.reset()
            cur_s = int(cur_s)
        else:
            cur_s = s_next
    s_state['s'] = cur_s; s_state['ret'] = cur_ret
    s_state['len'] = cur_len; s_state['inadm'] = cur_inadm


def compute_gae(rewards, values, dones, next_value, gamma: float, lam: float):
    T = len(rewards)
    advantages = np.zeros(T, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(T)):
        if t == T - 1:
            next_non_terminal = 1.0 - dones[t]
            next_v = next_value
        else:
            next_non_terminal = 1.0 - dones[t]
            next_v = values[t + 1]
        delta = rewards[t] + gamma * next_v * next_non_terminal - values[t]
        last_gae = delta + gamma * lam * next_non_terminal * last_gae
        advantages[t] = last_gae
    returns = advantages + np.asarray(values, dtype=np.float32)
    return advantages, returns


def run_ppo(seed: int, n_episodes: int, use_mask: bool = False,
            lr: float = 5e-3, n_steps_per_rollout: int = 500,
            n_minibatches: int = 1, update_epochs: int = 6,
            gae_lambda: float = 0.4, gamma: float = 1.0,
            clip_coef: float = 0.5, ent_coef: float = 0.005,
            vf_coef: float = 0.3, max_grad_norm: float = 0.4,
            target_kl: float = 0.001, normalize_adv: bool = True,
            eval_every_eps: int = 1000, n_eval_eps: int = 500,
            csv_path: Path | None = None, device: str = 'cpu') -> dict:

    tag = ('AA_PPO_T' if use_mask else 'PPO_T')
    run_id = f'{tag}_s{seed}'
    if csv_path is None:
        csv_path = RES_DIR / 'cleanrl_ppo.csv'
    hp = dict(algo=tag, lr=lr, n_steps=n_steps_per_rollout, n_minibatches=n_minibatches,
              update_epochs=update_epochs, gae_lambda=gae_lambda, gamma=gamma,
              clip_coef=clip_coef, ent_coef=ent_coef, vf_coef=vf_coef,
              max_grad_norm=max_grad_norm, target_kl=target_kl,
              normalize_adv=normalize_adv, use_mask=use_mask, seed=seed)
    log = RunLogger(run_id=run_id, algo=tag, seed=seed, hp=hp, csv_path=csv_path)
    log.info(f'Start: hp={hp}')

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Always pull mask (used for diagnostic inadm-rate tracking even when not enforcing)
    mask_arr_full = get_admissibility_mask().astype(np.int8)
    mask_arr = mask_arr_full if use_mask else None  # used inside policy if not None
    env = make_env(seed=seed)
    s0, _ = env.reset(seed=seed); s0 = int(s0)
    s_state = {'s': s0, 'ret': 0.0, 'len': 0, 'inadm': 0}

    policy = TabularPolicy().to(device)
    opt = optim.Adam(policy.parameters(), lr=lr, eps=1e-5)

    n_episodes_done = [0]
    n_inadm_steps = [0]
    n_total_steps = [0]
    # Sliding window of last 1000 episode stats (paper reporting protocol)
    train_returns: list[float] = []; train_ep_lens: list[int] = []; train_inadm: list[float] = []

    last_eval_at = 0
    while n_episodes_done[0] < n_episodes:
        # Collect rollout
        s_buf, a_buf, lp_buf, v_buf, r_buf, d_buf, m_buf = [], [], [], [], [], [], []
        ep_returns: list[float] = []; ep_lens: list[int] = []; ep_inadm: list[float] = []
        collect_rollout(env, policy, n_steps_per_rollout, mask_arr_full, use_mask,
                        s_buf, a_buf, lp_buf, v_buf, r_buf, d_buf, m_buf,
                        s_state, ep_returns, ep_lens, ep_inadm,
                        n_episodes_done, n_inadm_steps, n_total_steps, device)
        train_returns.extend(ep_returns); train_ep_lens.extend(ep_lens); train_inadm.extend(ep_inadm)
        if len(train_returns) > 1000:
            train_returns = train_returns[-1000:]
            train_ep_lens = train_ep_lens[-1000:]
            train_inadm = train_inadm[-1000:]

        # Compute GAE
        s_arr = np.asarray(s_buf, dtype=np.int64)
        a_arr = np.asarray(a_buf, dtype=np.int64)
        lp_arr = np.asarray(lp_buf, dtype=np.float32)
        v_arr = np.asarray(v_buf, dtype=np.float32)
        r_arr = np.asarray(r_buf, dtype=np.float32)
        d_arr = np.asarray(d_buf, dtype=np.float32)
        # bootstrap value
        with torch.no_grad():
            s_last = torch.tensor([s_state['s']], dtype=torch.long, device=device)
            _, v_last = policy(s_last)
            v_last = float(v_last.item())
        adv, ret = compute_gae(r_arr, v_arr, d_arr, v_last, gamma, gae_lambda)
        if normalize_adv:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # PPO update
        T = len(s_buf)
        batch_size = max(1, T // n_minibatches)
        idx = np.arange(T)
        early_stop = False
        for epoch in range(update_epochs):
            rng.shuffle(idx)
            for start in range(0, T, batch_size):
                mb = idx[start:start + batch_size]
                s_mb = torch.tensor(s_arr[mb], dtype=torch.long, device=device)
                a_mb = torch.tensor(a_arr[mb], dtype=torch.long, device=device)
                lp_mb = torch.tensor(lp_arr[mb], dtype=torch.float32, device=device)
                adv_mb = torch.tensor(adv[mb], dtype=torch.float32, device=device)
                ret_mb = torch.tensor(ret[mb], dtype=torch.float32, device=device)
                if mask_arr is not None:
                    m_mb = torch.tensor(np.stack([m_buf[i] for i in mb]),
                                        dtype=torch.float32, device=device)
                else:
                    m_mb = None
                logits, values = policy(s_mb)
                if m_mb is not None:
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
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
                opt.step()
                # Target KL early stop
                if target_kl is not None and target_kl > 0:
                    with torch.no_grad():
                        approx_kl = ((ratio - 1) - (new_lp - lp_mb)).mean().item()
                    if approx_kl > target_kl:
                        early_stop = True; break
            if early_stop:
                break

        # Checkpoint (train EMA over last 1000 eps; paper protocol)
        if crossed_milestones(last_eval_at, n_episodes_done[0], eval_every_eps) or n_episodes_done[0] >= n_episodes:
            last_eval_at = n_episodes_done[0]
            if train_returns:
                ret_arr = np.asarray(train_returns)
                mr = float(ret_arr.mean()); se = float(ret_arr.std() / np.sqrt(len(ret_arr)))
                ml = float(np.mean(train_ep_lens)); inadm = float(np.mean(train_inadm))
            else:
                mr, se, ml, inadm = float('nan'), float('nan'), float('nan'), float('nan')
            log.log(episodes=n_episodes_done[0], steps=n_total_steps[0],
                    train_return_smooth=mr,
                    eval_return=mr, eval_se=se, eval_ep_len=ml, inadm_rate=inadm)

    # Save final policy
    with torch.no_grad():
        all_logits = policy.logits_table.clone()
        if mask_arr is not None:
            m_t = torch.tensor(mask_arr, dtype=torch.float32, device=device)
            all_logits = torch.where(m_t.bool(), all_logits,
                                     torch.full_like(all_logits, NEG_INF_TORCH))
        pi_arr = all_logits.argmax(dim=1).cpu().numpy()
    np.save(RES_DIR / f'policy_{run_id}.npy', pi_arr.astype(np.int32))
    log.info(f'Saved policy. Inadmissible train rate = {n_inadm_steps[0] / max(1, n_total_steps[0]):.4f}')
    return dict(final_pi=pi_arr, run_id=run_id, hp=hp)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mask', action='store_true', help='AA-PPO-T variant')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--n_episodes', type=int, default=300_000)
    p.add_argument('--eval_every_eps', type=int, default=1000)
    p.add_argument('--n_eval_eps', type=int, default=500)  # unused
    p.add_argument('--csv_tag', type=str, default='cleanrl_ppo')
    args = p.parse_args()
    csv_path = RES_DIR / f'{args.csv_tag}.csv'
    t0 = time.time()
    run_ppo(args.seed, args.n_episodes, use_mask=args.mask,
            eval_every_eps=args.eval_every_eps, n_eval_eps=args.n_eval_eps,
            csv_path=csv_path)
    print(f'done in {time.time()-t0:.1f}s')
