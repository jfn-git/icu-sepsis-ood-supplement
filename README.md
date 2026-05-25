# Supplementary code — *When Mean Imputation Hides Unsupported Actions*

Reproduction code for the ICU-Sepsis out-of-distribution-action study. The paper
diagnoses a hidden failure mode of ICU-Sepsis's default `mean` imputation rule and
shows that **behavior-level support control** is the load-bearing fix, using the
benchmark's exact optimal value `V*` as a measurement instrument.

The repository has two self-contained parts:

```
diagnostics/        Exact-V* diagnostics + mechanism experiments (main story)
cross_algorithm/    Cross-algorithm training pipeline (DQN / PPO / AA-* / AA-MBRL)
```

Both use the publicly available **ICU-Sepsis** benchmark
(`pip install icu_sepsis`); no private data is required.

---

## `diagnostics/` — exact evaluation and mechanism

The mechanism, remedy-spectrum, offline, and supplementary results, plus the exact
re-evaluation of the cross-algorithm policies. Every metric is computed exactly by
value iteration on the shipped dynamics (no rollout noise).

```bash
cd diagnostics
pip install -r requirements.txt          # includes icu_sepsis
python scripts/run_baselines.py          # Table 1  (Random / Clinician / Optimal)
python scripts/run_component_ablation.py # Table 2 + Fig 1  (component ablation, Q-leakage)
python scripts/plot_exact_learning_curve.py   # Fig 2  (exact distance-to-V* curves)
python scripts/run_offline_datasize.py   # Fig 3  (offline empirical-MDP sweep)
python scripts/run_penalty_sweep.py      # Fig 5  (penalty remedy spectrum)
python scripts/run_expert_prior.py       # Fig 6  (expert-guided exploration)
python scripts/run_robustness.py         # Fig 7  (algorithms x strategies)
python scripts/run_deadend_analysis.py   # Fig 8  (dead-end structure)
python scripts/eval_teammate_policies.py # Table 3 (exact re-eval of saved policies)
python scripts/verify_mean_imputation.py # Sec 3  (inadmissible row = admissible mean to 7e-16)
python scripts/compute_dynamics_stats.py # Sec 3  (|A_adm| median/mean, etc.)
```

Outputs are written to `diagnostics/results/<experiment>/summary.json` and
`diagnostics/figures/`. `python tests/test_sanity.py` runs a quick self-check.

`results/teammate_policies/policy_*.npy` are the saved deterministic policies from
the cross-algorithm pipeline; `eval_teammate_policies.py` re-evaluates them exactly
to produce Table 3. They were trained by the code in `cross_algorithm/` (below).

## `cross_algorithm/` — training pipeline

The cross-algorithm baselines and admissibility-aware variants whose saved policies
Table 3 re-evaluates: Q-learning / SARSA, DQN, PPO (+ shaping / KL / full variants),
and the model-based AA-MBRL.

```bash
cd cross_algorithm
pip install -r requirements.txt
bash scripts/run_all.sh                  # trains all methods, writes saved policies
```

See `cross_algorithm/README.md` for the per-file layout and method details.

---

## Notes

- The two parts use independent environments; install each part's
  `requirements.txt` in its own directory.
- All experiments use 5 seeds. Reported numbers are seed means; figures show the
  uncertainty convention stated in the paper (95% CI for line plots, ±std for bar
  charts, ±1 SE for the benchmark rollout curve).
- `cross_algorithm/` is released under the MIT License (see its `LICENSE`); the
  combined supplement is released under the MIT License at the repository root.
