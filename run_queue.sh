#!/bin/bash
# Runs one worker's share of the experiments in the report (two workers ran side by side on a 2-core CPU).
# Afterwards run `python baselines.py` for the benchmark agents.
# Safe to re-run: finished runs are skipped and interrupted runs resume from their last checkpoint.
# Usage: bash run_queue.sh A    or    bash run_queue.sh B
cd "$(dirname "$0")"
mkdir -p results/logs

run() {
  # run <name> <train.py arguments...>
  name=$1
  shift
  if [ ! -f results/$name/summary.json ]; then
    python train.py "$@" >> results/logs/$name.log 2>&1 || exit 1
  fi
  if [ ! -f results/$name/eval_summary.json ]; then
    python evaluate.py --run results/$name >> results/logs/$name.log 2>&1 || exit 1
  fi
}

MAIN="--frames 1000000 --checkpoint-every 25000"
LONG="--frames 7000000 --checkpoint-every 50000 --tag _long"

if [ "$1" == "A" ]; then
  run dqn_pixels_seed1     --algo dqn    --obs pixels --seed 1 $MAIN
  run double_pixels_seed2  --algo double --obs pixels --seed 2 $MAIN
  run dqn_pixels_seed3     --algo dqn    --obs pixels --seed 3 $MAIN
  run dqn_ram_seed1        --algo dqn    --obs ram    --seed 1 $MAIN
  run dqn_ram_seed2        --algo dqn    --obs ram    --seed 2 $MAIN
  run dqn_ram_seed3        --algo dqn    --obs ram    --seed 3 $MAIN
  run dqn_ram_seed1_lr5e-05   --algo dqn --obs ram --seed 1 $MAIN --lr 0.00005 --tag _lr5e-05
  run dqn_ram_seed1_lr0.00025 --algo dqn --obs ram --seed 1 $MAIN --lr 0.00025 --tag _lr0.00025
  run dqn_ram_seed1_long      --algo dqn    --obs ram --seed 1 $LONG
fi

if [ "$1" == "B" ]; then
  run double_pixels_seed1  --algo double --obs pixels --seed 1 $MAIN
  run dqn_pixels_seed2     --algo dqn    --obs pixels --seed 2 $MAIN
  run double_pixels_seed3  --algo double --obs pixels --seed 3 $MAIN
  run double_ram_seed1     --algo double --obs ram    --seed 1 $MAIN
  run double_ram_seed2     --algo double --obs ram    --seed 2 $MAIN
  run double_ram_seed3     --algo double --obs ram    --seed 3 $MAIN
  run dqn_ram_seed1_lr0.0005  --algo dqn --obs ram --seed 1 $MAIN --lr 0.0005 --tag _lr0.0005
  run double_ram_seed1_long   --algo double --obs ram --seed 1 $LONG
fi
echo "worker $1 finished"
