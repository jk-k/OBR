#!/bin/bash
#SBATCH --job-name=group_corr_smoke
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
mkdir -p /leonardo_scratch/large/userexternal/jzhang03/adaptive_g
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

OUT_GROUPS=$SCR/adaptive_g/groups_corr_full.json
OUT_CORR_ROOT=$SCR/adaptive_g/corr_abs

rm -f "$OUT_GROUPS"

echo "[INFO] job=$SLURM_JOB_ID host=$(hostname) time=$(date)"
echo "[INFO] groups_out=$OUT_GROUPS"
echo "[INFO] corr_abs_root=$OUT_CORR_ROOT"

srun python3 main.py \
  --model meta-llama/Llama-2-7b-hf \
  --rotate \
  --rotate_mode hadamard \
  --adaptive_g_pairs \
  --adaptive_g_mode online \
  --adaptive_g_save_groups "$OUT_GROUPS" \
  --adaptive_g_save_corr_abs "$OUT_CORR_ROOT" \
  --adaptive_g_corr_abs_dtype float16 \
  --adaptive_g_corr_abs_diag_mode keep_one \
  --adaptive_g_corr_abs_subsample 0 \
  --adaptive_g_corr_abs_strict_io \
  --adaptive_g_corr_abs_min_free_gb 20 \
  --seed 0 \
  --cal_dataset wikitext2 \
  --adaptive_g_topk 1 \
  --nsamples 16 \
  --bsz 1 \
  --w_bits 16 --a_bits 16 --k_bits 16 --v_bits 16 \
  --adaptive_g_token_sample 64 \
  --adaptive_g_max_batches 2 \
  --adaptive_g_edge_threshold 0.9 \
  --adaptive_g_eps_chol 0.01 \
  --adaptive_g_eps_clip 0.1 \
  --adaptive_g_stat_dtype float32 \
  --adaptive_g_layers "self_attn.q_proj.module,self_attn.k_proj.module,self_attn.v_proj.module,self_attn.o_proj.module,mlp.gate_proj.module,mlp.down_proj.module,mlp.up_proj.module" \
  --adaptive_g_max_layers 224

echo "EXIT_CODE=$?"
ls -lh "$OUT_GROUPS" || true

python3 - << 'PY'
import glob
import json
import os
import torch

groups = "/leonardo_scratch/large/userexternal/jzhang03/adaptive_g/groups_corr_smoke.json"
corr_root = "/leonardo_scratch/large/userexternal/jzhang03/adaptive_g/corr_abs"

print("[CHECK] groups exists:", os.path.exists(groups))
if os.path.exists(groups):
    j = json.load(open(groups))
    keys = sorted(j.get("layers", {}).keys())
    print("[CHECK] groups num_layers_entries =", len(keys))
    print("[CHECK] groups keys =", keys)

dirs = sorted(glob.glob(os.path.join(corr_root, "*", "*")))
print("[CHECK] corr run dirs =", len(dirs))
if not dirs:
    raise SystemExit("no corr_abs run dir found")
latest = dirs[-1]
print("[CHECK] latest corr dir =", latest)

manifest = os.path.join(latest, "manifest.json")
print("[CHECK] manifest exists:", os.path.exists(manifest))
if not os.path.exists(manifest):
    raise SystemExit("manifest.json missing")

m = json.load(open(manifest))
mods = m.get("modules", [])
ok_mods = [x for x in mods if x.get("status") == "ok"]
print("[CHECK] manifest expected_files =", m.get("run", {}).get("expected_files"))
print("[CHECK] manifest modules =", len(mods), "ok =", len(ok_mods))

pts = sorted(glob.glob(os.path.join(latest, "*.pt")))
print("[CHECK] pt files =", len(pts))
if not pts:
    raise SystemExit("no corr tensor pt files found")

for p in pts:
    obj = torch.load(p, map_location="cpu")
    t = obj["tensor"]
    d = t.diag()
    print("[CHECK]", os.path.basename(p), "shape=", tuple(t.shape), "dtype=", str(t.dtype),
          "diag_min=", float(d.min()), "diag_max=", float(d.max()))
PY
