#!/bin/bash
#SBATCH --job-name=rl-probe-tokens
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x-%j.out
# Per-token probe outputs for the messages delivered to the executor (needs a finished detect run's
# episodes.jsonl and role_probes.joblib in the config's out_dir). gpt-oss-20b in bf16 needs a 48 GB card.
source slurm/common.sh
python -m rolelaunder probe-tokens --config "$CONFIG" ${EXTRA_ARGS:-}
