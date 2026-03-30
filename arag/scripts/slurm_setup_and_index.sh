#!/bin/bash
#SBATCH -J arag_setup_index
#SBATCH -p gpu
#SBATCH -t 02:00:00
#SBATCH --gpus=1
#SBATCH --constraint=v100|a40|a100|l40s
#SBATCH --mem=16G
#SBATCH -c 4
#SBATCH -o logs/setup_index_%j.out
#SBATCH -e logs/setup_index_%j.err

set -e

ARAG_DIR="/project/pi_dagarwal_umass_edu/project_22/vgandhi/arag"
CONDA_ENV="/project/pi_dagarwal_umass_edu/project_22/vgandhi/conda/envs/arag"

cd "$ARAG_DIR"
mkdir -p logs

# Load conda
module load conda/latest
module load cuda/12.6

# Create env if it doesn't exist
if [ ! -d "$CONDA_ENV" ]; then
    echo "Creating conda environment at $CONDA_ENV ..."
    conda create --prefix "$CONDA_ENV" python=3.11 -y
fi

PIP="$CONDA_ENV/bin/pip"
PYTHON="$CONDA_ENV/bin/python"

# Install arag with all dependencies
echo "Installing arag[full] ..."
$PIP install -e ".[full]"

# Also install torch with CUDA support for embeddings
echo "Installing torch with CUDA ..."
$PIP install torch --index-url https://download.pytorch.org/whl/cu121

# Build embedding index for musique
echo "Building embedding index for musique ..."
$PYTHON scripts/build_index.py \
    --chunks data/musique/chunks.json \
    --output data/musique/index \
    --model Qwen/Qwen3-Embedding-0.6B \
    --device cuda:0 \
    --batch-size 8

echo "Done! Index built at data/musique/index"
