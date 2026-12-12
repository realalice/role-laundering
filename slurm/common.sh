# Sourced by every job script. Adjust the environment activation for your setup.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source "${VENV:-.venv}/bin/activate"   # or: conda activate rolelaunder
[ -f .env ] && source .env
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} config=$CONFIG"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true
