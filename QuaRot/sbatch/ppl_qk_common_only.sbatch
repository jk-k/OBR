#!/bin/bash
#SBATCH --job-name=ppl_qk_common_only
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --account=IscrB_WearUsFM
#SBATCH --output=/leonardo_scratch/large/userexternal/jzhang03/slurm_logs/%x_%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/jzhang03/slurm_logs/%x_%j.err

set -euo pipefail

mkdir -p /leonardo_scratch/large/userexternal/jzhang03/slurm_logs
mkdir -p /leonardo_scratch/large/userexternal/jzhang03/tmp
mkdir -p /leonardo_scratch/large/userexternal/jzhang03/torch_extensions

export SCR=/leonardo_scratch/large/userexternal/jzhang03
export SCRATCH=$SCR
export HF_HOME=$SCR/hf
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export TMPDIR=$SCR/tmp
export TORCH_EXTENSIONS_DIR=$SCR/torch_extensions

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1

source /leonardo/home/userexternal/jzhang03/scratch/venvs/obr_py311/bin/activate
cd /leonardo_work/IscrB_WearUsFM/jzhang03/OBR/QuaRot

# Full 224-module online groups.json generated previously.
GROUPS_JSON=/leonardo_scratch/large/userexternal/jzhang03/adaptive_g/groups_full.json

echo "[INFO] job=$SLURM_JOB_ID host=$(hostname) time=$(date)"
echo "[INFO] groups_json=$GROUPS_JSON"
echo "[INFO] qk_common_only=on diff_mode=zero"

srun python3 main.py \
  --model meta-llama/Llama-2-7b-hf \
  --hf_token "${HF_TOKEN:-}" \
  --rotate --rotate_mode hadamard \
  --adaptive_g_pairs \
  --adaptive_g_mode offline \
  --adaptive_g_load_groups "$GROUPS_JSON" \
  --adaptive_g_missing_layer_policy skip \
  --seed 0 \
  --cal_dataset wikitext2 \
  --eval_dataset wikitext2 \
  --adaptive_g_token_sample 256 \
  --adaptive_g_max_batches 8 \
  --adaptive_g_topk 1 \
  --adaptive_g_edge_threshold 0.9 \
  --adaptive_g_eps_est 1e-4 \
  --adaptive_g_eps_mode trace_scale \
  --adaptive_g_eps_chol 1e-2 \
  --adaptive_g_eps_clip 1e-1 \
  --adaptive_g_fallback_norm_ratio 3.0 \
  --adaptive_g_shared_partition off \
  --adaptive_g_qk_common_only \
  --adaptive_g_qk_common_only_diff_mode keep \
  --adaptive_g_layers "self_attn.q_proj.module,self_attn.k_proj.module,self_attn.v_proj.module,self_attn.o_proj.module,mlp.gate_proj.module,mlp.down_proj.module,mlp.up_proj.module" \
  --adaptive_g_max_layers 224 \
  --adaptive_g_calib_data_hash "ee36692c2cda7ce9d5aec27f33322539aba6dc7c1fe32d44bdb20ff1f3c79ac3" \
  --w_bits 4 --a_bits 16 --k_bits 16 --v_bits 16 \
  --nsamples 16 --bsz 1 \
  --percdamp 0.1 \
  --ppl_eval

echo "EXIT_CODE=$?"
