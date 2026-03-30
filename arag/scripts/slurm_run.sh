#!/bin/bash
#SBATCH -J arag_run
#SBATCH -p gpu
#SBATCH -t 04:00:00
#SBATCH --gpus=1
#SBATCH --constraint=v100|a40|a100|l40s
#SBATCH --mem=16G
#SBATCH -c 8
#SBATCH -o logs/run_%j.out
#SBATCH -e logs/run_%j.err

set -e

ARAG_DIR="/project/pi_dagarwal_umass_edu/project_22/vgandhi/arag"

# ---- Load API credentials ----
source "$ARAG_DIR/configs/.env"
# --------------------------------
CONDA_ENV="/project/pi_dagarwal_umass_edu/project_22/vgandhi/conda/envs/arag"

cd "$ARAG_DIR"
mkdir -p logs results/musique

module load conda/latest
module load cuda/12.6

PYTHON="$CONDA_ENV/bin/python"

echo "Running A-RAG on MuSiQue (40 questions, 5 workers) ..."
$PYTHON scripts/batch_runner.py \
    --config configs/musique.yaml \
    --questions data/musique/questions.json \
    --output results/musique \
    --limit 40 \
    --workers 5 \
    --overwrite

echo "Evaluating results ..."
$PYTHON scripts/eval.py \
    --predictions results/musique/predictions.jsonl \
    --workers 5

echo "Done! Check results/musique/ for outputs."


# sbatch -A pi_dagarwal_umass_edu scripts/slurm_run.sh