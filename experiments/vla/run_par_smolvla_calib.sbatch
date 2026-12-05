#!/bin/bash
#SBATCH -J par_vla_smolc
#SBATCH -p gpu
#SBATCH --gres=gpu:2
#SBATCH -N 1 -n 1 -c 16
#SBATCH -t 03:00:00
#SBATCH -o /scratch/ma25m004/latent_repr/runs/par_vla_smolc_%j.out
# PAR-governed SmolVLA LIBERO eval. Reuses the exact working invocation from
# Latent-Representation/scripts/slurm/eval_lerobot_libero.sbatch (incl. the
# camera rename_map that fixes job 672902's feature mismatch), but runs it
# through experiments/vla/par_smolvla_eval.py so every vec env's actions pass
# through PAR's VLASafetyFilter. NO_CHAIN avoids touching the user's job queue.
set -uo pipefail
export NO_CHAIN=1
PULSE=/home/ma25m004/Pulse
cd /home/ma25m004/Latent-Representation
source scripts/env.sh
export HF_HUB_OFFLINE=1 LIBERO_CONFIG_PATH=$LR_ROOT/libero_config/lerobot
export MUJOCO_GL=egl
export PYTHONPATH=$PULSE/src
export PAR_EXP=exp33_par_vla_smolvla_calib PAR_WORKSPACE="-0.35,0.20,-0.30,0.50,0.90,1.25" PAR_VMAX=2.0
PY=$LR_ROOT/envs/lerobot/bin/python
OUT=$PULSE/paper/figures/vla_smolvla_calib
mkdir -p "$OUT" "$PULSE/paper/figures/vla_videos"

echo "node $(hostname) job ${SLURM_JOB_ID:-?}"; nvidia-smi --query-gpu=name --format=csv,noheader
$PY -c "import mujoco, lerobot, par; print('mujoco', mujoco.__version__, '| par import ok')"

CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 \
$PY "$PULSE/experiments/vla/par_smolvla_eval.py" \
  --policy.path=lerobot/smolvla_libero --policy.device=cuda --policy.n_action_steps=10 \
  '--rename_map={"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --env.type=libero --env.task=libero_spatial --env.max_parallel_tasks=1 --env.episode_length=220 \
  --eval.n_episodes=20 --eval.batch_size=10 --seed=42 --output_dir="$OUT"
rc=$?
echo "eval exit $rc"

# Harvest a few rollout videos for the paper.
n=0
while IFS= read -r f; do
  cp "$f" "$PULSE/paper/figures/vla_videos/smolvlac_$(basename "$f")" && n=$((n+1))
  [ "$n" -ge 6 ] && break
done < <(find "$OUT" -name '*.mp4' 2>/dev/null)
echo "copied $n video(s) to paper/figures/vla_videos"

$PY "$PULSE/experiments/aggregate_results.py" || true
echo "=== exp32 result ==="; cat "$PULSE/experiments/results/exp32_par_vla_smolvla.json" 2>/dev/null
exit $rc
