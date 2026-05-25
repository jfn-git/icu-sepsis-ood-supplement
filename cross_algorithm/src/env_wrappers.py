"""Wrappers for ICU-Sepsis online RL.

- StateVectorObs: replace discrete state index with the 47-dim state_vector
                  from env.info. Required for NN-based methods to be "deep".
- AdmissibleMask: exposes action_masks() for sb3-contrib MaskablePPO and
                  records inadmissible-action rate for diagnostics.
- SOFAShapingReward: potential-based reward shaping with Φ(s) = -SOFA(s)/15.
                  Preserves optimal policy (Ng et al. 1999) but adds dense signal.
"""
from __future__ import annotations
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class StateVectorObs(gym.ObservationWrapper):
    """Convert Discrete(716) obs into the 47-dim state_vector from info."""
    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(47,), dtype=np.float32)
        self._last_vec = np.zeros(47, dtype=np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_vec = np.asarray(info['state_vector'], dtype=np.float32)
        return self._last_vec.copy(), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        if 'state_vector' in info:
            self._last_vec = np.asarray(info['state_vector'], dtype=np.float32)
        return self._last_vec.copy(), r, term, trunc, info

    def action_masks(self):
        return self.env.action_masks()


class AdmissibleMask(gym.Wrapper):
    """Tracks current admissible_actions and exposes action_masks() (MaskablePPO API).

    Also records `inadmissible_attempts` count in info for diagnostics. The
    underlying ICU-Sepsis env already maps inadmissible actions to a uniform
    distribution over admissible ones, so we *don't* override the action — we
    only mask at policy-output time via action_masks().
    """
    def __init__(self, env: gym.Env, num_actions: int = 25):
        super().__init__(env)
        self.num_actions = num_actions
        self._adm = np.ones(num_actions, dtype=bool)
        self._n_inadm = 0
        self._n_steps = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._set_adm(info)
        self._n_inadm = 0; self._n_steps = 0
        return obs, info

    def _set_adm(self, info):
        adm = info.get('admissible_actions', None)
        m = np.zeros(self.num_actions, dtype=bool)
        if adm is not None and len(adm) > 0:
            m[np.asarray(adm, dtype=int)] = True
        else:
            m[:] = True
        self._adm = m

    def action_masks(self):
        return self._adm.copy()

    def step(self, action):
        a = int(action)
        if not self._adm[a]:
            self._n_inadm += 1
        self._n_steps += 1
        obs, r, term, trunc, info = self.env.step(action)
        self._set_adm(info)
        info['inadmissible_rate'] = self._n_inadm / max(1, self._n_steps)
        return obs, r, term, trunc, info


class SOFAShapingReward(gym.Wrapper):
    """Potential-based reward shaping using SOFA score.

    Φ(s) = -SOFA(s) / sofa_norm  (negative because higher SOFA = sicker = worse)
    Shaping: F(s, s') = γ·Φ(s') - Φ(s)   added to reward.
    Terminal Φ = 0 by convention (absorbing terminal states have no organ-failure
    progression). Preserves optimal policy under Ng et al. (1999) when γ is fixed.

    Also stores `info['raw_reward']` so eval can still report unshaped returns.
    """

    def __init__(self, env: gym.Env, sofa_array: np.ndarray,
                 gamma: float = 1.0, sofa_norm: float = 15.0,
                 shaping_coef: float = 1.0,
                 terminal_states: tuple = (713, 714, 715)):
        super().__init__(env)
        self.sofa = np.asarray(sofa_array, dtype=np.float64)
        self.gamma = gamma
        self.sofa_norm = float(sofa_norm)
        self.shaping_coef = float(shaping_coef)
        self.terminal_states = set(int(s) for s in terminal_states)
        self._last_s: int | None = None

    def _phi(self, s: int) -> float:
        if s in self.terminal_states:
            return 0.0
        return -float(self.sofa[int(s)]) / self.sofa_norm

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_s = int(obs)
        return obs, info

    def step(self, action):
        s_prev = self._last_s
        obs, r, term, trunc, info = self.env.step(action)
        s_next = int(obs)
        F = self.gamma * self._phi(s_next) - self._phi(s_prev if s_prev is not None else s_next)
        info['raw_reward'] = float(r)
        info['shaping_F'] = float(F)
        r_shaped = float(r) + self.shaping_coef * F
        self._last_s = s_next
        return obs, r_shaped, term, trunc, info
