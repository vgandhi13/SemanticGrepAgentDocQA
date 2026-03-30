#!/bin/bash
#SBATCH -J ouragent_text_react_v2
#SBATCH -p gpu
#SBATCH -t 04:00:00
#SBATCH --gpus=1
#SBATCH --constraint=v100|a40|a100|l40s
#SBATCH --mem=16G
#SBATCH -c 8
#SBATCH -o logs/text_react_v2_%j.out
#SBATCH -e logs/text_react_v2_%j.err

set -e

ARAG_DIR="/project/pi_dagarwal_umass_edu/project_22/vgandhi/arag"
CONDA_ENV="/project/pi_dagarwal_umass_edu/project_22/vgandhi/conda/envs/arag"

# ---- Load API credentials ----
source "$ARAG_DIR/configs/.env"
# --------------------------------

cd "$ARAG_DIR"
mkdir -p logs results/musique_text_react_v2

module load conda/latest

PYTHON="$CONDA_ENV/bin/python"

echo "Running OurAgent (text-react v2) on MuSiQue (40 questions, 5 workers) ..."
$PYTHON OurAgent/DynamicChunking/batch_runner_text_v2.py \
    --config configs/musique.yaml \
    --questions data/musique/questions.json \
    --output results/musique_text_react_v2 \
    --limit 40 \
    --workers 5 \
    --overwrite

echo "Evaluating results ..."
$PYTHON scripts/eval.py \
    --predictions results/musique_text_react_v2/predictions.jsonl \
    --workers 5

echo "Done! Check results/musique_text_react_v2/ for outputs."

# sbatch -A pi_dagarwal_umass_edu OurAgent/DynamicChunking/slurm_run_text_react_v2.sh
