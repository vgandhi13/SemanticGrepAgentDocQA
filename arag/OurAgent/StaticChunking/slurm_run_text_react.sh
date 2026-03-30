#!/bin/bash
#SBATCH -J static_text_react
#SBATCH -p gpu
#SBATCH -t 04:00:00
#SBATCH --gpus=1
#SBATCH --constraint=v100|a40|a100|l40s
#SBATCH --mem=16G
#SBATCH -c 8
#SBATCH -o logs/static_text_react_%j.out
#SBATCH -e logs/static_text_react_%j.err

set -e

ARAG_DIR="/project/pi_dagarwal_umass_edu/project_22/vgandhi/arag"
CONDA_ENV="/project/pi_dagarwal_umass_edu/project_22/vgandhi/conda/envs/arag"

# ---- Load API credentials ----
source "$ARAG_DIR/configs/.env"
# --------------------------------

cd "$ARAG_DIR"
mkdir -p logs results/musique_static_text_react

module load conda/latest
module load cuda/12.6

PYTHON="$CONDA_ENV/bin/python"

echo "Running StaticChunking Text-ReAct on MuSiQue (40 questions, 5 workers) ..."
$PYTHON OurAgent/StaticChunking/batch_runner_text.py \
    --config configs/musique.yaml \
    --questions data/musique/questions.json \
    --output results/musique_static_text_react \
    --limit 40 \
    --workers 5 \
    --overwrite

echo "Evaluating results ..."
$PYTHON scripts/eval.py \
    --predictions results/musique_static_text_react/predictions.jsonl \
    --workers 5

echo "Done! Check results/musique_static_text_react/ for outputs."

# sbatch -A pi_dagarwal_umass_edu OurAgent/StaticChunking/slurm_run_text_react.sh
