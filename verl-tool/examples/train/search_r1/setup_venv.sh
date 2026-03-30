#!/bin/bash
#SBATCH --job-name=verl_setup
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 0-04:00:00
#SBATCH -o logs/setup_env_%j.out
#SBATCH -e logs/setup_env_%j.err
#SBATCH -A pi_sniekum_umass_edu

set -euo pipefail

PROJECT_DIR="/project/pi_sniekum_umass_edu/vgandhi"
VERL_TOOL_DIR="$PROJECT_DIR/verl-tool"
CONDA_ENV="$PROJECT_DIR/conda/envs/verl-tool"

echo "================================================================"
echo "  verl-tool Environment Setup"
echo "  Job ID : $SLURM_JOB_ID"
echo "  Node   : $SLURMD_NODENAME"
echo "  Time   : $(date)"
echo "================================================================"

# ─── Step 1: Create conda env & install packages ──────────────────────────
echo ""
echo ">>> Step 1a: Loading conda and CUDA modules..."
module load conda/latest
module load cuda/12.8

echo ">>> Step 1b: Activating env..."
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"

cd "$VERL_TOOL_DIR"

echo ">>> Step 1c: Installing flash-attn..."
pip install flash-attn --no-build-isolation --no-cache-dir

echo ">>> Step 1d: Installing wandb..."
pip install wandb

echo ""
echo ">>> Step 1 complete: conda env ready at $CONDA_ENV"
echo ""

# ─── Step 2: Download retriever index ─────────────────────────────────────
echo ">>> Step 2a: Downloading retriever index..."
mkdir -p "$VERL_TOOL_DIR/data/search_r1/retriever_index"
python verl/examples/sglang_multiturn/search_r1_like/local_dense_retriever/download.py \
    --save_path ./data/search_r1/retriever_index

echo ">>> Step 2b: Concatenating index parts..."
cat ./data/search_r1/retriever_index/part_* > ./data/search_r1/retriever_index/e5_Flat.index

echo ">>> Step 2c: Decompressing wiki corpus..."
gzip -d ./data/search_r1/retriever_index/wiki-18.jsonl.gz

echo ""
echo ">>> Step 2 complete: retriever index ready"
echo ""

# ─── Step 3: Prepare training data ────────────────────────────────────────
echo ">>> Step 3: Preparing training data..."
python examples/data_preprocess/search_r1.py \
    --local_dir ./data/search_r1/training_data \
    --prefix_type search_r1

echo ""
echo ">>> Step 3 complete: training data ready"
echo ""

echo "================================================================"
echo "  Setup complete at $(date)"
echo "  Next: sbatch examples/train/search_r1/launch.sh"
echo "================================================================"
