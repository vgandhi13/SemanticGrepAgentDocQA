#!/bin/bash
#SBATCH --job-name=search_r1_retriever
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=v100|a40|l40s
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 1-12:00:00
#SBATCH -o logs/retrieval_server_%j.out
#SBATCH -e logs/retrieval_server_%j.err
#SBATCH -A pi_dagarwal_umass_edu

# ─── FAISS Retrieval Server (E5 + GPU FAISS) ────────────────────────────────
# Runs on a small GPU. The training job reads the ready-file to find this
# server's address, then sends search queries over HTTP.
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

PROJECT_DIR="/project/pi_dagarwal_umass_edu/project_22/vgandhi"
VERL_TOOL_DIR="$PROJECT_DIR/verl-tool"
CONDA_ENV="$PROJECT_DIR/conda/envs/verl-tool"
DATA_DIR="$VERL_TOOL_DIR/data/search_r1"

READY_FILE="$VERL_TOOL_DIR/.retrieval_server_ready"
PORT=8000

echo "================================================================"
echo "  FAISS Retrieval Server"
echo "  Job ID : $SLURM_JOB_ID"
echo "  Node   : $SLURMD_NODENAME"
echo "  GPU    : $CUDA_VISIBLE_DEVICES"
echo "================================================================"

module load conda/latest
PYTHON="$CONDA_ENV/bin/python"

# Sanity checks
index_file="$DATA_DIR/retriever_index/e5_Flat.index"
corpus_file="$DATA_DIR/retriever_index/wiki-18.jsonl"
if [ ! -f "$index_file" ]; then
    echo "[ERROR] FAISS index not found: $index_file"
    exit 1
fi
if [ ! -f "$corpus_file" ]; then
    echo "[ERROR] Corpus not found: $corpus_file"
    exit 1
fi

cd "$VERL_TOOL_DIR"
mkdir -p logs

# Clean stale ready-file
rm -f "$READY_FILE"

cleanup() {
    echo "[$(date)] Cleaning up..."
    rm -f "$READY_FILE"
    echo "[$(date)] Done."
}
trap cleanup EXIT

# Start the retrieval server
echo "[$(date)] Starting retrieval server on port $PORT with --faiss_gpu..."
$PYTHON verl_tool/servers/tools/utils/retrieval_server.py \
    --index_path "$index_file" \
    --corpus_path "$corpus_file" \
    --topk 3 \
    --retriever_name e5 \
    --retriever_model intfloat/e5-base-v2 \
    --faiss_gpu &
SERVER_PID=$!

# Wait for the server to be ready by probing /retrieve
HOST=$(hostname -i | awk '{print $1}')
echo "[$(date)] Waiting for retrieval server at http://$HOST:$PORT ..."
MAX_WAIT=120
for i in $(seq 1 $MAX_WAIT); do
    # Probe with a dummy query
    if curl -sf -X POST "http://127.0.0.1:$PORT/retrieve" \
        -H "Content-Type: application/json" \
        -d '{"queries":["test"],"topk":1}' >/dev/null 2>&1; then
        echo "[$(date)] Retrieval server ready after $((i * 5))s"
        break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "[ERROR] Retrieval server died. Check logs/retrieval_server_${SLURM_JOB_ID}.err"
        exit 1
    fi
    if [ $i -eq $MAX_WAIT ]; then
        echo "[ERROR] Retrieval server not ready after $((MAX_WAIT * 5))s"
        exit 1
    fi
    sleep 5
done

# Write ready-file so the training job can find us
echo "http://$HOST:$PORT/retrieve" > "$READY_FILE"
echo "[$(date)] Ready-file written: $READY_FILE"
echo "  RETRIEVER_URL=http://$HOST:$PORT/retrieve"

# Keep running until the job is cancelled or walltime expires
echo "[$(date)] Retrieval server running. Waiting for training job to finish..."
wait $SERVER_PID

# Usage:
#   RETRIEVER_JOB=$(sbatch --parsable examples/train/search_r1/slurm_retrieval_server.sh)
#   sbatch --dependency=after:$RETRIEVER_JOB examples/train/search_r1/slurm_train_3b.sh
