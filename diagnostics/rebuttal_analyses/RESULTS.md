# Rebuttal experiment results (all numbers, with reproduce commands)

All scripts: `python rebuttal/experiments/<script>.py`. Reuse the unchanged `src/` and the shipped
env. JSON outputs in `rebuttal/experiments/results/`.

## 01 — state-level + weighted rates (`01_state_and_weighted.py`)  [R1 W2/3, R2 Q2, R3 Q2, R2 tau-proxy]
Weighted deployed unsupported-action rate (5 seeds, 50k episodes):

| method | unweighted | d0-weighted | occupancy-weighted | dist-V* |
|---|---|---|---|---|
| vanilla | 0.871 | 0.908 | 0.853 | 0.0896 |
| behavior_only | 0.000 | 0.000 | 0.000 | 0.0693 |
| full_mask | 0.000 | 0.000 | 0.000 | 0.0693 |

→ the 87% is not a low-visitation artifact (all three weightings agree; d0 even higher).

Vanilla unsupported-selection, state-level strata:
- by |Adm(s)|: **=1 (n=237) 0.966 · 2-3 (n=72) 0.900 · 4-5 (n=352) 0.830 · ≥6 (n=52) 0.673**
- by SOFA quartile: 0.858 / 0.880 / 0.879 / 0.866 (flat across severity)
- by visitation: top-10% (n=72) 0.831 · bottom-90% (n=641) 0.875

→ pervasive; worst where support is thinnest; the |Adm| spread is the tau-robustness proxy.

## 02 — behavior-weighted imputation variant (`02_behavior_weighted_imputation.py`)  [R3 Q3]
J*(uniform)=J*(behavior-weighted)=0.8751. Vanilla Q-learning, 5 seeds, identical sampler:

| imputation | unsupported | occ-weighted | dist-V* | Q-leakage |
|---|---|---|---|---|
| uniform mean (shipped) | 0.865 | 0.848 | 0.0900 | +0.455 |
| behavior-policy-weighted | 0.863 | 0.848 | 0.0894 | +0.457 |

→ pathology invariant to the averaging weights (also cross-validates our sampler vs the paper's vanilla).

## 03 — offline data-estimated mask (`03_offline_empirical_mask.py`)  [R2 Q3/minor3]
Deployed TRULY-unsupported rate (vs oracle), mean over 5 seeds:

| method | N=1k | N=5k | N=25k | N=100k |
|---|---|---|---|---|
| naive (mean-impute) | 0.594 | 0.465 | 0.542 | 0.857 |
| masked (oracle) | 0.000 | 0.000 | 0.000 | 0.000 |
| masked_emp@τ=5 | 0.656 | 0.504 | 0.087 | 0.250 |
| masked_emp@τ=10 | 0.659 | 0.649 | 0.245 | **0.047** |

realized dist-V* at N=100k: oracle 0.0645, emp@10 **0.0635**, naive 0.0935.
empirical-mask vs oracle (precision/recall): emp@10 → N=100k **P=0.98 / R=0.86**; emp@5 → P=0.76/R=0.98.
→ a count-threshold mask estimated from data recovers the oracle benefit as N grows; no oracle labels needed.
→ honest nuance: at small N the estimated set is conservative (low recall) — expected when support is unobserved.

## 04 — init/exploration robustness (`04_init_exploration_robustness.py`)  [R2 Q4]
3 seeds. Deployed unsupported / dist-V* / value:

| condition | vanilla | behavior_only |
|---|---|---|
| zero init, ε_end=0.05 (paper) | 0.866 / 0.0905 / 0.785 | **0.000** / 0.0695 / 0.806 |
| optimistic init | 0.823 / 0.0825 / 0.793 | **0.000** / 0.0212 / 0.854 |
| random init | 0.867 / 0.0896 / 0.786 | **0.000** / 0.0681 / 0.807 |
| ε_end=0.01 (low) | 0.863 / 0.0898 / 0.785 | **0.000** / 0.0735 / 0.802 |
| ε_end=0.20 (high) | 0.864 / 0.0895 / 0.786 | **0.000** / 0.0437 / 0.831 |

→ behavior masking → 0.000 deployed unsupported in every condition; vanilla fails in every condition.
→ nuance: optimistic init rescales absolute Q (so the leakage value shifts) but deployment/value conclusions hold.

## 05 — masking LOCATION vs INITIALIZATION (`05_masking_location_vs_init.py`)  [R4 follow-up]
3 seeds, matched to exp04 (so vanilla/behavior_only reproduce the numbers already sent to R4).
Adds the `full_mask` arm (target max ALSO restricted to Adm(sn)). distance-to-V* (mean):

| arm | zero | optimistic | random |
|---|---|---|---|
| vanilla | 0.0905 | 0.0825 | 0.0896 |
| behavior_only | 0.0695 | 0.0212 | 0.0681 |
| full_mask | 0.0695 | 0.0263 | 0.0647 |

→ behavior_only ≈ full_mask at EVERY init (deployed-unsupported 0.000 for both throughout).
→ the optimistic-init value-gap improvement (~0.069→~0.02) accrues to BOTH masking arms equally,
   so it is an **initialization/exploration** effect (optimism → more uniform coverage of Adm(s) →
   better admissible-action estimates → better greedy policy), NOT a **masking-location** effect.
→ answers R4's follow-up: masking location (behavior vs target) is immaterial to the value gap;
   initialization is the variable that moves it.

## verify_audit.py  [R2 Q5]
Eq.(mean): max |inadmissible row − admissible mean| = **7.216e-16** (15,587 pairs). J* via exact VI = **0.8751**
(random 0.781, clinician 0.787). Reproduces the paper's headline facts in one script.
