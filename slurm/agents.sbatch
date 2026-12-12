#!/bin/bash
#SBATCH --job-name=rl-agents
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=slurm/logs/%x-%j.out
# gpt-oss-20b in bf16 uses ~42 GB: request a 48 GB card or larger (A6000, A100, H100), e.g. --gres=gpu:a6000:1,
# using the GPU type names that `sinfo -o "%P %G"` shows on your cluster.
# Partition and account are passed on the command line by submit.sh.
VENV=${AGENTS_VENV:-${VENV:-.venv}}  # vLLM often wants its own env: set AGENTS_VENV
source slurm/common.sh
python -m rolelaunder agents --config "$CONFIG" ${EXTRA_ARGS:-}
