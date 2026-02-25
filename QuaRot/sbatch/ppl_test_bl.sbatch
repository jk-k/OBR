#!/bin/bash
#SBATCH --job-name=ppl_micro_baseline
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

echo "SANITY stdout: job=$SLURM_JOB_ID time=$(date) host=$(hostname) pwd=$(pwd)"
echo "SANITY stderr line" 1>&2

mkdir -p /leonardo_scratch/large/userexternal/jzhang03/slurm_logs
mkdir -p /leonardo_scratch/large/userexternal/jzhang03/tmp
mkdir -p /leonardo_scratch/large/userexternal/jzhang03/torch_extensions

export SCR=/leonardo_scratch/large/userexternal/jzhang03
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

srun python3 main.py \
  --model meta-llama/Llama-2-7b-hf \
  --hf_token "$HF_TOKEN" \
  --rotate --rotate_mode hadamard \
  --seed 0 \
  --cal_dataset wikitext2 \
  --eval_dataset wikitext2 \
  --w_bits 4 --a_bits 16 --k_bits 16 --v_bits 16 \
  --nsamples 16 --bsz 1 \
  --percdamp 0.1 \
  --ppl_eval

echo "EXIT_CODE=$?"