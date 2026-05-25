#!/bin/bash
# Run all E1-E4 experiments at 5 seeds × 300k episodes.
# Usage: ./run_all.sh [n_episodes]
# Log filenames are aligned with the RunLogger run_id (one file per run).

set -u
N_EPS=${1:-300000}
EVAL_EVERY=${EVAL_EVERY:-1000}
N_EVAL_EPS=${N_EVAL_EPS:-500}
SEEDS="0 1 2 3 4"

cd "$(dirname "$0")"
mkdir -p logs results

# Clear stale CSVs so we get fresh headers
rm -f results/aa_tabular.csv results/aa_mbrl.csv \
      results/aa_mbrl_ablation.csv \
      results/cleanrl_ppo.csv results/cleanrl_dqn.csv \
      results/cleanrl_ppo_shaped.csv \
      results/cleanrl_ppo_kl.csv results/cleanrl_ppo_full.csv

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

launch() {
    local logfile=$1; shift
    nohup "$@" > "$logfile" 2>&1 &
}

# --- E1/E2 numpy: Q-Learning, AA-Q, Sarsa, AA-Sarsa ---
for seed in $SEEDS; do
    launch logs/QLearning_s${seed}.log      python aa_tabular.py --algo q             --seed $seed --n_episodes $N_EPS --eval_every_eps $EVAL_EVERY --csv_tag aa_tabular
    launch logs/AA_QLearning_s${seed}.log   python aa_tabular.py --algo q --mask      --seed $seed --n_episodes $N_EPS --eval_every_eps $EVAL_EVERY --csv_tag aa_tabular
    launch logs/Sarsa_s${seed}.log          python aa_tabular.py --algo s             --seed $seed --n_episodes $N_EPS --eval_every_eps $EVAL_EVERY --csv_tag aa_tabular
    launch logs/AA_Sarsa_s${seed}.log       python aa_tabular.py --algo s --mask      --seed $seed --n_episodes $N_EPS --eval_every_eps $EVAL_EVERY --csv_tag aa_tabular
done

# --- E1/E2 AA-MBRL variants ---
for seed in $SEEDS; do
    launch logs/AA_MBRL_greedy_s${seed}.log     python aa_mbrl.py --variant greedy       --seed $seed --n_episodes $N_EPS --eval_every_eps $EVAL_EVERY --csv_tag aa_mbrl
    launch logs/AA_MBRL_UCB_s${seed}.log        python aa_mbrl.py --variant ucb          --seed $seed --n_episodes $N_EPS --eval_every_eps $EVAL_EVERY --csv_tag aa_mbrl
done

# --- E3 ablation: -mask variant of MBRL ---
for seed in $SEEDS; do
    launch logs/MBRL_UCB_noMask_s${seed}.log   python aa_mbrl.py --variant no_mask_ucb   --seed $seed --n_episodes $N_EPS --eval_every_eps $EVAL_EVERY --csv_tag aa_mbrl_ablation
done

# --- E1 deep calibration: PPO_T, AA-PPO_T, DQN_T, AA-DQN_T ---
for seed in $SEEDS; do
    launch logs/PPO_T_s${seed}.log              python cleanrl_ppo.py                   --seed $seed --n_episodes $N_EPS --eval_every_eps $EVAL_EVERY --csv_tag cleanrl_ppo
    launch logs/AA_PPO_T_s${seed}.log           python cleanrl_ppo.py --mask            --seed $seed --n_episodes $N_EPS --eval_every_eps $EVAL_EVERY --csv_tag cleanrl_ppo
    launch logs/DQN_T_s${seed}.log              python cleanrl_dqn.py                   --seed $seed --n_episodes $N_EPS --eval_every_eps $EVAL_EVERY --csv_tag cleanrl_dqn
    launch logs/AA_DQN_T_s${seed}.log           python cleanrl_dqn.py --mask            --seed $seed --n_episodes $N_EPS --eval_every_eps $EVAL_EVERY --csv_tag cleanrl_dqn
done

# --- Ours: AA-PPO variants on top of mask ---
for seed in $SEEDS; do
    launch logs/AA_PPO_Shaped_s${seed}.log      python cleanrl_ppo_shaped.py            --seed $seed --n_episodes $N_EPS --eval_every_eps $EVAL_EVERY --csv_tag cleanrl_ppo_shaped
    launch logs/AA_PPO_KL_s${seed}.log          python cleanrl_ppo_kl.py                --seed $seed --n_episodes $N_EPS --eval_every_eps $EVAL_EVERY --csv_tag cleanrl_ppo_kl
    launch logs/AA_PPO_Full_s${seed}.log        python cleanrl_ppo_full.py              --seed $seed --n_episodes $N_EPS --eval_every_eps $EVAL_EVERY --csv_tag cleanrl_ppo_full
done

echo
echo "=== All runs launched ==="
echo "Total processes: $(jobs -p | wc -l)"
echo "Monitor with:  tail -f logs/*.log"
echo "Check CSVs at: results/*.csv"
