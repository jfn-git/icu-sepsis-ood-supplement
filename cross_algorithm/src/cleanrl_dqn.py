"""CleanRL-style tabular DQN with paper Table-11 hyperparameters.

Paper Table-11 DQN row:
  lr=0.001, buffer=10 000, batch=64, ε_start=1.0, ε_end=0.001,
  exploration_fraction=0.25, learning_starts=10 000, training_frequency=10,
  target_network_update_frequency=512, γ=1.0, Polyak τ=0.01.

Representation: one-hot 716-d → linear Q head (716 × 25 weights = tabular Q).
"""
from __future__ import annotations
import argparse, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import deque

from common import (NS, NA, make_env, RunLogger,
                    get_admissibility_mask, RES_DIR, crossed_milestones)

NEG_INF_TORCH = -1e8


class TabularQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.Q_table = nn.Parameter(torch.zeros(NS, NA))

    def forward(self, s_idx: torch.Tensor):
        return self.Q_table[s_idx]


def _eps(t: int, total: int, start: float, end: float, frac: float) -> float:
    end_step = max(1, int(frac * total))
    if t >= end_step:
        return end
    return start + (end - start) * (t / end_step)


def run_dqn(seed: int, n_episodes: int, use_mask: bool = False,
            lr: float = 1e-3, buffer_size: int = 10_000, batch_size: int = 64,
            eps_start: float = 1.0, eps_end: float = 0.001,
            exploration_fraction: float = 0.25,
            learning_starts: int = 10_000, training_frequency: int = 10,
            target_update_frequency: int = 512, polyak_tau: float = 0.01,
            gamma: float = 1.0,
            eval_every_eps: int = 1000, n_eval_eps: int = 500,
            csv_path: Path | None = None, device: str = 'cpu') -> dict:

    tag = ('AA_DQN_T' if use_mask else 'DQN_T')
    run_id = f'{tag}_s{seed}'
    if csv_path is None:
        csv_path = RES_DIR / 'cleanrl_dqn.csv'
    hp = dict(algo=tag, lr=lr, buffer=buffer_size, batch=batch_size,
              eps_start=eps_start, eps_end=eps_end,
              exploration_fraction=exploration_fraction,
              learning_starts=learning_starts, training_frequency=training_frequency,
              target_update_frequency=target_update_frequency,
              polyak_tau=polyak_tau, gamma=gamma, use_mask=use_mask, seed=seed)
    log = RunLogger(run_id=run_id, algo=tag, seed=seed, hp=hp, csv_path=csv_path)
    log.info(f'Start: hp={hp}')

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    mask_arr_full = get_admissibility_mask().astype(np.int8)
    mask_arr = mask_arr_full if use_mask else None

    qnet = TabularQ().to(device)
    qtar = TabularQ().to(device)
    qtar.load_state_dict(qnet.state_dict())
    opt = optim.Adam(qnet.parameters(), lr=lr)

    buf_s = deque(maxlen=buffer_size); buf_a = deque(maxlen=buffer_size)
    buf_r = deque(maxlen=buffer_size); buf_sn = deque(maxlen=buffer_size)
    buf_d = deque(maxlen=buffer_size)

    env = make_env(seed=seed)
    s, _ = env.reset(seed=seed); s = int(s)
    n_episodes_done = 0
    n_steps = 0
    # Sliding window for last-1000-ep statistics
    train_returns: list[float] = []; train_ep_lens: list[int] = []; train_inadm: list[float] = []
    ep_ret = 0.0; ep_len = 0; ep_inadm = 0
    last_eval_at = 0

    # Use n_episodes as proxy for exploration schedule denominator
    eps_total_eps = int(n_episodes)

    while n_episodes_done < n_episodes:
        eps_t = _eps(n_episodes_done, eps_total_eps, eps_start, eps_end, exploration_fraction)
        # Action
        if rng.random() < eps_t:
            if mask_arr is not None:
                adm = np.where(mask_arr[s])[0]
                a = int(rng.choice(adm)) if len(adm) else int(rng.integers(NA))
            else:
                a = int(rng.integers(NA))
        else:
            with torch.no_grad():
                q = qnet.Q_table[s].detach().cpu().numpy()
            if mask_arr is not None:
                q = np.where(mask_arr[s], q, -1e8)
            a = int(q.argmax())
        if mask_arr_full[s, a] == 0:
            ep_inadm += 1
        s_next, r, term, trunc, info = env.step(a)
        s_next = int(s_next); done = term or trunc; n_steps += 1; ep_ret += r; ep_len += 1
        buf_s.append(s); buf_a.append(a); buf_r.append(float(r))
        buf_sn.append(s_next); buf_d.append(float(done))

        if done:
            n_episodes_done += 1
            train_returns.append(ep_ret); train_ep_lens.append(ep_len)
            train_inadm.append(ep_inadm / max(1, ep_len))
            if len(train_returns) > 1000:
                train_returns.pop(0); train_ep_lens.pop(0); train_inadm.pop(0)
            ep_ret = 0.0; ep_len = 0; ep_inadm = 0
            s, _ = env.reset(); s = int(s)
        else:
            s = s_next

        # Learn
        if n_steps >= learning_starts and n_steps % training_frequency == 0 and len(buf_s) >= batch_size:
            idx = rng.integers(0, len(buf_s), size=batch_size)
            bs = np.fromiter((buf_s[i] for i in idx), dtype=np.int64, count=batch_size)
            ba = np.fromiter((buf_a[i] for i in idx), dtype=np.int64, count=batch_size)
            br = np.fromiter((buf_r[i] for i in idx), dtype=np.float32, count=batch_size)
            bsn = np.fromiter((buf_sn[i] for i in idx), dtype=np.int64, count=batch_size)
            bd = np.fromiter((buf_d[i] for i in idx), dtype=np.float32, count=batch_size)
            with torch.no_grad():
                qn = qtar.Q_table[torch.tensor(bsn, device=device)]
                if mask_arr is not None:
                    m_next = torch.tensor(mask_arr[bsn], dtype=torch.float32, device=device)
                    qn = torch.where(m_next.bool(), qn, torch.full_like(qn, NEG_INF_TORCH))
                qn_max = qn.max(dim=1).values
                target = torch.tensor(br, device=device) + gamma * (1 - torch.tensor(bd, device=device)) * qn_max
            q_pred = qnet.Q_table[torch.tensor(bs, device=device), torch.tensor(ba, device=device)]
            loss = F.smooth_l1_loss(q_pred, target)
            opt.zero_grad(); loss.backward(); opt.step()
            # Target update
            if n_steps % target_update_frequency == 0:
                with torch.no_grad():
                    for p_t, p in zip(qtar.parameters(), qnet.parameters()):
                        p_t.data.mul_(1 - polyak_tau).add_(p.data, alpha=polyak_tau)

        # Checkpoint (train EMA over last 1000 eps; paper protocol)
        if crossed_milestones(last_eval_at, n_episodes_done, eval_every_eps) and n_episodes_done > 0:
            last_eval_at = n_episodes_done
            if train_returns:
                ret_arr = np.asarray(train_returns)
                mr = float(ret_arr.mean()); se = float(ret_arr.std() / np.sqrt(len(ret_arr)))
                ml = float(np.mean(train_ep_lens)); inadm = float(np.mean(train_inadm))
            else:
                mr, se, ml, inadm = float('nan'), float('nan'), float('nan'), float('nan')
            log.log(episodes=n_episodes_done, steps=n_steps,
                    train_return_smooth=mr,
                    eval_return=mr, eval_se=se, eval_ep_len=ml, inadm_rate=inadm)

    # Final policy save
    with torch.no_grad():
        Q = qnet.Q_table.detach().cpu().numpy()
        if mask_arr is not None:
            Q = np.where(mask_arr.astype(bool), Q, -1e8)
        pi_arr = Q.argmax(axis=1)
    np.save(RES_DIR / f'policy_{run_id}.npy', pi_arr.astype(np.int32))
    # Final checkpoint
    if train_returns:
        ret_arr = np.asarray(train_returns)
        mr = float(ret_arr.mean()); se = float(ret_arr.std() / np.sqrt(len(ret_arr)))
        ml = float(np.mean(train_ep_lens)); inadm = float(np.mean(train_inadm))
        log.log(episodes=n_episodes_done, steps=n_steps,
                train_return_smooth=mr,
                eval_return=mr, eval_se=se, eval_ep_len=ml, inadm_rate=inadm)
    return dict(final_pi=pi_arr, run_id=run_id, hp=hp)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mask', action='store_true', help='AA-DQN-T variant')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--n_episodes', type=int, default=300_000)
    p.add_argument('--eval_every_eps', type=int, default=1000)
    p.add_argument('--n_eval_eps', type=int, default=500)  # unused
    p.add_argument('--csv_tag', type=str, default='cleanrl_dqn')
    args = p.parse_args()
    csv_path = RES_DIR / f'{args.csv_tag}.csv'
    t0 = time.time()
    run_dqn(args.seed, args.n_episodes, use_mask=args.mask,
            eval_every_eps=args.eval_every_eps, n_eval_eps=args.n_eval_eps,
            csv_path=csv_path)
    print(f'done in {time.time()-t0:.1f}s')
