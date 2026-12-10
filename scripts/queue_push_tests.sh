#!/usr/bin/env bash
# Two tests of why FlowDPG's critic push hurts on new tasks (pilot: BC 93% vs FlowDPG 61%).
# Same pilot setting (Spatial 0 1 2, seed 0), cells measured with 50 episodes:
#   1. push only from round 2 of each stage: the critic first trains a full round on the new
#      task's own rollouts before it may steer the actor
#   2. a smaller push: alpha 0.1 instead of 0.5
# Waits while another continual.py run (e.g. the seed-1 runs) is using the GPU.
#   tmux new -s pushtests   then   bash scripts/queue_push_tests.sh
set -euo pipefail
cd "$(dirname "$0")/.."
while pgrep -f "scripts/continual.py --method" > /dev/null; do
  echo "$(date '+%a %H:%M') another run is using the GPU, checking again in 10 min"; sleep 600
done
COMMON=(--method fdpg_cumulative --suite libero_spatial --order 0 1 2 --seed 0 --eval_episodes 50)
echo "=== $(date '+%a %d %b %H:%M') start push from round 2"
python scripts/continual.py "${COMMON[@]}" --push_from_round 2 2>&1 | tee -a "$DATA/test_push2.log"
echo "=== $(date '+%a %d %b %H:%M') start alpha 0.1"
python scripts/continual.py "${COMMON[@]}" --fdpg alpha=0.1 2>&1 | tee -a "$DATA/test_alpha01.log"
echo "=== $(date '+%a %d %b %H:%M') done"
for v in push2 alpha0.1; do
  r="$DATA/continual/fdpg_cumulative_libero_spatial_o0-1-2_s0_$v"
  echo "--- $v"
  python scripts/report.py "$r/cells.jsonl"
done
