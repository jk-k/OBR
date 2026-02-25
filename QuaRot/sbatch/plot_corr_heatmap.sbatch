#!/bin/bash
#SBATCH --job-name=plot_corr_heatmap
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_lprod
#SBATCH --account=IscrB_WearUsFM
#SBATCH --output=/leonardo_scratch/large/userexternal/jzhang03/slurm_logs/%x_%j.out
#SBATCH --error=/leonardo_scratch/large/userexternal/jzhang03/slurm_logs/%x_%j.err

set -euo pipefail

mkdir -p /leonardo_scratch/large/userexternal/jzhang03/slurm_logs
mkdir -p /leonardo_scratch/large/userexternal/jzhang03/adaptive_g
mkdir -p /leonardo_scratch/large/userexternal/jzhang03/tmp

export SCR=/leonardo_scratch/large/userexternal/jzhang03
export SCRATCH=$SCR
export HF_HOME=$SCR/hf
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export TMPDIR=$SCR/tmp

source /leonardo/home/userexternal/jzhang03/scratch/venvs/obr_py311/bin/activate
cd /leonardo_work/IscrB_WearUsFM/jzhang03/OBR/QuaRot

# 你给出的 .pt 文件所在父目录（本目录应包含 7 个 .pt）
CORR_DIR=/leonardo_scratch/large/userexternal/jzhang03/adaptive_g/corr_abs/20260225_173338/20260225_174031

RUN_ID=run_$(date +%Y%m%d_%H%M%S)
OUT_DIR=$SCR/adaptive_g/heatmaps/$RUN_ID
mkdir -p "$OUT_DIR"

echo "[INFO] job=$SLURM_JOB_ID host=$(hostname) time=$(date)"
echo "[INFO] corr_dir=$CORR_DIR"
echo "[INFO] out_dir=$OUT_DIR"

mapfile -t PT_FILES < <(find "$CORR_DIR" -maxdepth 1 -type f -name "*.pt" | sort)
echo "[INFO] found_pt_files=${#PT_FILES[@]}"
if [ "${#PT_FILES[@]}" -eq 0 ]; then
  echo "[ERROR] no .pt files found under $CORR_DIR"
  exit 1
fi

for pt in "${PT_FILES[@]}"; do
  echo "[INFO] plotting: $pt"
  python3 -u scripts/plot_corr_heatmap.py \
    --corr_pt "$pt" \
    --out_dir "$OUT_DIR" \
    --mode full \
    --zoom_n 512 \
    --start max_top1 \
    --seed 0 \
    --dpi 150 \
    --vmin 0 --vmax 1 \
    --band_k 32 \
    --stability_runs 3
done

echo "[INFO] done. outputs in $OUT_DIR"
ls -lh "$OUT_DIR" | sed -n '1,200p'
