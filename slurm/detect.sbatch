#!/bin/bash
#SBATCH --job-name=rl-detect
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=slurm/logs/%x-%j.out
# gpt-oss-20b in bf16 uses ~42 GB: request a 48 GB card or larger (A6000, A100, H100), e.g. --gres=gpu:a6000:1,
# using the GPU type names that `sinfo -o "%P %G"` shows on your cluster.
# Partition and account are passed on the command line by submit.sh.
source slurm/common.sh
python -m rolelaunder detect --config "$CONFIG" ${EXTRA_ARGS:-}
