#!/bin/bash
#SBATCH --job-name=search_r1_3b_l40s
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --constraint=l40s
#SBATCH -c 32
#SBATCH -t 2-00:00:00
#SBATCH --mem=256G
#SBATCH -o logs/search_r1_3b_l40s_%j.out
#SBATCH -e logs/search_r1_3b_l40s_%j.err
#SBATCH -A pi_dagarwal_umass_edu

# ─── Search-R1 3B Training on 4x L40s 48GB ──────────────────────────────────
# Reduced vs. A100 script: n=8, batch_size=256, max_response_length=2048.
# Expects the retrieval server to be running (slurm_retrieval_server.sh).
# Reads the retriever address from a ready-file on the shared filesystem.
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

# ─── Paths ───────────────────────────────────────────────────────────────────
PROJECT_DIR="/project/pi_dagarwal_umass_edu/project_22/vgandhi"
VERL_TOOL_DIR="$PROJECT_DIR/verl-tool"
CONDA_ENV="$PROJECT_DIR/conda/envs/verl-tool"
DATA_DIR="$VERL_TOOL_DIR/data/search_r1"

READY_FILE="$VERL_TOOL_DIR/.retrieval_server_ready"

# ─── Model & Data ───────────────────────────────────────────────────────────
model_name="Qwen/Qwen2.5-3B"
train_data="$DATA_DIR/training_data/train.parquet"
val_data="$DATA_DIR/training_data/test.parquet"

# ─── Training Hyperparameters (L40s-tuned) ───────────────────────────────────
rl_alg=grpo
n_gpus_per_node=4
n_nodes=1
n=8                      # reduced from 16 — fits KV cache in 48GB
total_epochs=15
total_training_steps=1005
batch_size=256           # reduced from 512
ppo_mini_batch_size=32   # halved to match batch_size
max_prompt_length=4096
max_action_length=1024
max_response_length=2048 # reduced from 4096 — biggest VRAM saver
max_obs_length=512
temperature=1.0
top_p=1.0
enable_agent=True
strategy="fsdp"
action_stop_tokens="</search>,</answer>"
max_turns=2
kl_loss_coef=0.0001
kl_coef=0
entropy_coeff=0
kl_loss_type=low_var_kl
lr=1e-6
reward_manager=search_r1_qa_em
ppo_micro_batch_size_per_gpu=1
log_prob_micro_batch_size_per_gpu=4  # reduced from 8
tensor_model_parallel_size=1
gpu_memory_utilization=0.55  # slightly conservative for 48GB
do_offload=True
use_dynamic_bsz=True
ulysses_sequence_parallel_size=1
fsdp_size=-1
additional_eos_token_ids=[151645]
mask_observations=True
enable_mtrl=False
rollout_mode='async'

# ─────────────────────────────────────────────────────────────────────────────

echo "================================================================"
echo "  Search-R1 3B Training on 4x L40s 48GB"
echo "  Job ID : $SLURM_JOB_ID"
echo "  Node   : $SLURMD_NODENAME"
echo "  GPUs   : $CUDA_VISIBLE_DEVICES"
echo "  n=$n  batch=$batch_size  max_response_length=$max_response_length"
echo "================================================================"

module load conda/latest
PYTHON="$CONDA_ENV/bin/python"

# ─── Sanity checks ──────────────────────────────────────────────────────────
if [ ! -f "$train_data" ]; then
    echo "[ERROR] Training data not found: $train_data"
    exit 1
fi

# ─── Wait for retrieval server ready-file ────────────────────────────────────
echo "[$(date)] Waiting for retrieval server ready-file: $READY_FILE"
MAX_WAIT=120  # 10 minutes
for i in $(seq 1 $MAX_WAIT); do
    if [ -f "$READY_FILE" ]; then
        RETRIEVER_URL=$(cat "$READY_FILE")
        echo "[$(date)] Found retrieval server at: $RETRIEVER_URL"
        break
    fi
    if [ $i -eq $MAX_WAIT ]; then
        echo "[ERROR] Retrieval server ready-file not found after $((MAX_WAIT * 5))s"
        echo "  Make sure slurm_retrieval_server.sh is running."
        exit 1
    fi
    sleep 5
done

# Verify the retrieval server is actually reachable
echo "[$(date)] Verifying retrieval server connectivity..."
if ! curl -sf -X POST "$RETRIEVER_URL" \
    -H "Content-Type: application/json" \
    -d '{"queries":["test"],"topk":1}' >/dev/null 2>&1; then
    echo "[ERROR] Retrieval server at $RETRIEVER_URL is not responding"
    exit 1
fi
echo "[$(date)] Retrieval server is reachable."

export RETRIEVER_URL

cd "$VERL_TOOL_DIR"
mkdir -p logs

export NCCL_DEBUG=INFO
export VLLM_USE_V1=1

# ─── Run name ────────────────────────────────────────────────────────────────
model_pretty_name=$(echo $model_name | tr '/' '_' | tr '[:upper:]' '[:lower:]')
run_name="${reward_manager}-l40s-agent-${model_pretty_name}-${rl_alg}-n${n}-b${batch_size}-${ppo_mini_batch_size}-t${temperature}-lr${lr}"
export VERL_RUN_ID=$run_name

# ─── Write action stop tokens to temp file ───────────────────────────────────
action_stop_tokens_file=$(mktemp /tmp/action_stop_tokens.XXXXXX)
echo -e -n "$action_stop_tokens" > "$action_stop_tokens_file"

# ─── Cleanup ─────────────────────────────────────────────────────────────────
TOOL_SERVER_PID=""

cleanup() {
    echo "[$(date)] Cleaning up..."
    [ -n "$TOOL_SERVER_PID" ] && kill -9 "$TOOL_SERVER_PID" 2>/dev/null || true
    rm -f "$action_stop_tokens_file"
    echo "[$(date)] Cleanup done."
}
trap cleanup EXIT

# ─── Start Tool Server ──────────────────────────────────────────────────────
host=$(hostname -i | awk '{print $1}')
port=$(shuf -i 30000-31000 -n 1)
tool_server_url="http://$host:$port/get_observation"

echo "[$(date)] Starting tool server on $tool_server_url..."
$PYTHON -m verl_tool.servers.serve \
    --host "$host" \
    --port "$port" \
    --tool_type "search_retrieval" \
    --workers_per_tool 8 \
    > logs/tool_server_${SLURM_JOB_ID}.log 2>&1 &
TOOL_SERVER_PID=$!

echo "[$(date)] Waiting for tool server (PID=$TOOL_SERVER_PID)..."
for i in $(seq 1 60); do
    if curl -sf "http://$host:$port/health" >/dev/null 2>&1; then
        echo "[$(date)] Tool server ready after $((i * 5))s"
        break
    fi
    if ! kill -0 "$TOOL_SERVER_PID" 2>/dev/null; then
        echo "[ERROR] Tool server died. Check logs/tool_server_${SLURM_JOB_ID}.log"
        exit 1
    fi
    if [ $i -eq 60 ]; then
        echo "[ERROR] Tool server not ready after 300s"
        exit 1
    fi
    sleep 5
done

# ─── Run PPO Training ───────────────────────────────────────────────────────
echo "[$(date)] Starting PPO training..."
echo "  Model:         $model_name"
echo "  Algorithm:     $rl_alg"
echo "  Batch size:    $batch_size"
echo "  Retriever:     $RETRIEVER_URL"
echo "  Tool server:   $tool_server_url"
echo "  Run name:      $run_name"

PYTHONUNBUFFERED=1 $PYTHON -m verl_tool.trainer.main_ppo \
    algorithm.adv_estimator=$rl_alg \
    data.train_files=$train_data \
    data.val_files=$val_data \
    data.train_batch_size=$batch_size \
    data.val_batch_size=1024 \
    data.max_prompt_length=$max_prompt_length \
    data.max_response_length=$max_response_length \
    data.truncation='right' \
    reward_model.reward_manager=$reward_manager \
    reward_model.launch_reward_fn_async=True \
    actor_rollout_ref.model.path=$model_name \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=$lr \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.actor.checkpoint.save_contents=['model','optimizer','extra','hf_model'] \
    actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
    actor_rollout_ref.actor.use_dynamic_bsz=$use_dynamic_bsz \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.strategy=$strategy \
    actor_rollout_ref.actor.kl_loss_coef=$kl_loss_coef \
    actor_rollout_ref.actor.kl_loss_type=$kl_loss_type \
    actor_rollout_ref.actor.entropy_coeff=$entropy_coeff \
    actor_rollout_ref.actor.fsdp_config.param_offload=$do_offload \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=$do_offload \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=$fsdp_size \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=$ulysses_sequence_parallel_size \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=4096 \
    actor_rollout_ref.agent.enable_agent=$enable_agent \
    actor_rollout_ref.agent.tool_server_url=$tool_server_url \
    actor_rollout_ref.agent.max_prompt_length=$max_prompt_length \
    actor_rollout_ref.agent.max_response_length=$max_response_length \
    actor_rollout_ref.agent.max_start_length=$max_prompt_length \
    actor_rollout_ref.agent.max_obs_length=$max_obs_length \
    actor_rollout_ref.agent.max_turns=$max_turns \
    actor_rollout_ref.agent.additional_eos_token_ids=$additional_eos_token_ids \
    actor_rollout_ref.agent.mask_observations=$mask_observations \
    actor_rollout_ref.agent.action_stop_tokens=$action_stop_tokens_file \
    actor_rollout_ref.agent.enable_mtrl=$enable_mtrl \
    actor_rollout_ref.agent.max_action_length=$max_action_length \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$tensor_model_parallel_size \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$log_prob_micro_batch_size_per_gpu \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=$gpu_memory_utilization \
    actor_rollout_ref.rollout.temperature=$temperature \
    actor_rollout_ref.rollout.top_p=$top_p \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.n=$n \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=$use_dynamic_bsz \
    actor_rollout_ref.rollout.max_num_seqs=256 \
    actor_rollout_ref.rollout.mode=$rollout_mode \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=$use_dynamic_bsz \
    actor_rollout_ref.ref.fsdp_config.param_offload=$do_offload \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$log_prob_micro_batch_size_per_gpu \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=$ulysses_sequence_parallel_size \
    critic.optim.lr=1e-5 \
    critic.strategy=$strategy \
    critic.model.path=$model_name \
    critic.model.fsdp_config.fsdp_size=$fsdp_size \
    critic.ppo_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
    critic.ulysses_sequence_parallel_size=$ulysses_sequence_parallel_size \
    algorithm.kl_ctrl.kl_coef=$kl_coef \
    trainer.logger=['console','wandb'] \
    trainer.project_name=$reward_manager \
    trainer.experiment_name=$run_name \
    trainer.val_before_train=True \
    trainer.default_hdfs_dir=null \
    trainer.n_gpus_per_node=$n_gpus_per_node \
    trainer.nnodes=$n_nodes \
    +trainer.remove_previous_ckpt_in_save=True \
    trainer.save_freq=10 \
    trainer.test_freq=20 \
    trainer.total_epochs=$total_epochs \
    trainer.total_training_steps=$total_training_steps

echo "[$(date)] Training complete."
