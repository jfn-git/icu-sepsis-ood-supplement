# Rebuttal-period analyses (camera-ready supplement)

These scripts produce the additional analyses added during the NeurIPS review
period. They back the new appendix tables in the camera-ready paper and the
verification script promised in the author response.

## Where to put this folder
Copy this folder into the supplement repository as:

```
diagnostics/rebuttal_analyses/
```

The scripts locate the environment utilities automatically: each one walks up
from its own location to the first ancestor directory that contains
`src/env_utils.py` (i.e. `diagnostics/`), and imports the same
`src.env_utils` API used by the existing `diagnostics/scripts/*.py`. No path
editing is needed as long as the folder lives under `diagnostics/`.

## How to run
From inside `diagnostics/` (or anywhere, the path bootstrap is location-aware):

```bash
python rebuttal_analyses/01_state_and_weighted.py
python rebuttal_analyses/02_behavior_weighted_imputation.py
python rebuttal_analyses/03_offline_empirical_mask.py
python rebuttal_analyses/04_init_exploration_robustness.py
python rebuttal_analyses/05_masking_location_vs_init.py
python rebuttal_analyses/verify_audit.py
```

Each script prints a summary and (except `verify_audit.py`) writes a JSON result
into `rebuttal_analyses/results/`. All numbers reproduce `RESULTS.md`.

## What each script computes

| Script | Computes | Camera-ready table | Reviewer |
|---|---|---|---|
| `01_state_and_weighted.py` | unweighted / d0 / occupancy-weighted unsupported rate; state-level stratification by support-set size, SOFA, visitation | Tables A, B | R1, R2, R3, R4 |
| `02_behavior_weighted_imputation.py` | behavior-policy-weighted vs uniform mean imputation | (R3 response) | R3 |
| `03_offline_empirical_mask.py` | offline count-threshold mask estimated from finite data vs naive / oracle | Table D | R2 |
| `04_init_exploration_robustness.py` | behavior masking under different Q-init and exploration schedules | (R2/R4 response) | R2, R4 |
| `05_masking_location_vs_init.py` | behavior-only vs full masking across initializations | Table F | R4 |
| `verify_audit.py` | checks Eq.(mean) holds to machine precision (7e-16) and reproduces J*=0.875 | (R2 verification script) | R2 |

`RESULTS.md` lists every number with its reproduce command.

## Notes
- Reuses the unchanged `src/` of the repository; does not modify any existing code.
- Default protocol matches the main paper (5 seeds for 01-03, 3 seeds for 04-05;
  exact value iteration on the shipped ICU-Sepsis dynamics).
