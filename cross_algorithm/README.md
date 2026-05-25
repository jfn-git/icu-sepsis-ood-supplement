# Admissibility-Aware RL on ICU-Sepsis

Code, data, and paper for *Admissibility-Aware Reinforcement Learning
Closes the Optimality Gap on ICU-Sepsis*.

## Result

The benchmark's value-iteration optimum is **0.875**.

| Method                | Final return    | Gap to oracle |
|-----------------------|-----------------|---------------|
| Best published baseline (PPO_T) | 0.833 ± 0.006 | 0.042 |
| AA-PPO   (C1, mask)   | 0.862 ± 0.003   | 0.013         |
| AA-MBRL  (C2, model)  | 0.874 ± 0.003   | 0.001         |
| **AA-MBRL-KL** (C3, +π_expert) | **0.879 ± 0.004** | **matches oracle within seed variance** |

All numbers are mean ± 1 SE over 5 seeds, 5×10⁵ episodes each, paper
Table-11 hyperparameters unchanged.

## Layout

```
src/         Training and analysis code
  aa_mbrl.py            Online model-based RL on admissible action set
  aa_tabular.py         Q-Learning / SARSA (baseline + AA variants)
  cleanrl_ppo.py        Tabular PPO baseline + AA variant
  cleanrl_ppo_shaped.py AA-PPO + SOFA potential-based shaping
  cleanrl_ppo_kl.py     AA-PPO + KL-to-expert regularization
  cleanrl_ppo_full.py   AA-PPO + both
  cleanrl_dqn.py        Tabular DQN baseline + AA variant
  common.py             VI, dynamics loader, shared utilities
  env_wrappers.py       Admissibility mask / SOFA / expert-policy wrappers
  analyze.py            Aggregate all run CSVs into tables + figures

scripts/
  run_all.sh            Launch every method × 5 seeds in background

data/
  raw/         Per-checkpoint training CSVs (one per algorithm)
  summary/     Aggregated paper tables (e1-e7) + per-grid curves
  figures/     Paper figures (PNG)

paper/
  main.tex             NeurIPS-formatted manuscript
  neurips_2026.sty     Template
  figures/             Figures referenced by main.tex
```

## Reproduce

```bash
# 1) install deps
pip install -r requirements.txt

# 2) re-train (long; runs 5 seeds × 15 methods in background)
bash scripts/run_all.sh

# 3) regenerate every table + figure under data/
cd src && python analyze.py
```

`analyze.py` reads from `../data/raw/*.csv` and writes summary tables
+ figures into `../data/summary/` and `../data/figures/`.

## Citation

To be added.
