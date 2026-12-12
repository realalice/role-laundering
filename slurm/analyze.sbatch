#!/bin/bash
#SBATCH --job-name=rl-analyze
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/logs/%x-%j.out
source slurm/common.sh
python -m rolelaunder analyze --config "$CONFIG"
