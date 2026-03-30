#!/bin/bash
#SBATCH -J ouragent_run
#SBATCH -p cpu
#SBATCH -t 02:00:00
#SBATCH --mem=8G
#SBATCH -c 8
#SBATCH -o logs/ouragent_%j.out
#SBATCH -e logs/ouragent_%j.err

set -e

ARAG_DIR="/project/pi_dagarwal_umass_edu/project_22/vgandhi/arag"
CONDA_ENV="/project/pi_dagarwal_umass_edu/project_22/vgandhi/conda/envs/arag"

# ---- Load API credentials ----
source "$ARAG_DIR/configs/.env"
# --------------------------------

cd "$ARAG_DIR"
mkdir -p logs results/musique_window

module load conda/latest

PYTHON="$CONDA_ENV/bin/python"

echo "Running OurAgent on MuSiQue (40 questions, 5 workers) ..."
$PYTHON OurAgent/DynamicChunking/batch_runner.py \
    --config configs/musique.yaml \
    --questions data/musique/questions.json \
    --output results/musique_window \
    --limit 40 \
    --workers 5 \
    --overwrite

echo "Evaluating results ..."
$PYTHON scripts/eval.py \
    --predictions results/musique_window/predictions.jsonl \
    --workers 5

echo "Done! Check results/musique_window/ for outputs."

# sbatch -A pi_dagarwal_umass_edu OurAgent/DynamicChunking/slurm_run.sh
