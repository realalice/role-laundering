#!/bin/bash
# Submit the GPU pipeline as dependent jobs: probes and agents in parallel, then detect, then analyze.
#   RL_PARTITION=<gpu partition> RL_ACCOUNT=<account> bash slurm/submit.sh configs/midpoint.yaml
# Run `python -m rolelaunder make-data --config <config>` first if the config uses generated data.
set -euo pipefail
CONFIG=${1:?usage: submit.sh CONFIG}
FLAGS=(--export=ALL,CONFIG="$CONFIG")
[ -n "${RL_PARTITION:-}" ] && FLAGS+=(--partition="$RL_PARTITION")
[ -n "${RL_ACCOUNT:-}" ] && FLAGS+=(--account="$RL_ACCOUNT")
mkdir -p slurm/logs
p=$(sbatch --parsable "${FLAGS[@]}" slurm/probes.sbatch)
a=$(sbatch --parsable "${FLAGS[@]}" slurm/agents.sbatch)
d=$(sbatch --parsable "${FLAGS[@]}" --dependency=afterok:$p:$a slurm/detect.sbatch)
CPU_FLAGS=(--export=ALL,CONFIG="$CONFIG")
[ -n "${RL_CPU_PARTITION:-}" ] && CPU_FLAGS+=(--partition="$RL_CPU_PARTITION")
[ -n "${RL_ACCOUNT:-}" ] && CPU_FLAGS+=(--account="$RL_ACCOUNT")
n=$(sbatch --parsable "${CPU_FLAGS[@]}" --dependency=afterok:$d slurm/analyze.sbatch)
echo "probes=$p agents=$a detect=$d analyze=$n   (logs in slurm/logs/, outputs in the config's out_dir)"
