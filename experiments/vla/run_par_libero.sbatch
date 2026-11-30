#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:2
#SBATCH -t 02:00:00
#SBATCH -J par_vla
#SBATCH -o /scratch/ma25m004/latent_repr/runs/par_vla_%j.out
#SBATCH -e /scratch/ma25m004/latent_repr/runs/par_vla_%j.out
# PAR-governed Pi0 LIBERO rollout: starts the openpi policy server, then runs
# the PAR-governed client (par.integrations.libero wraps every env.step).
set -u
OPENPI=/scratch/ma25m004/latent_repr/src/openpi
PAR=/home/ma25m004/Pulse
PY=/scratch/ma25m004/latent_repr/envs/openpi/bin/python
CKPT=/scratch/ma25m004/latent_repr/ckpt/pi0_libero_pytorch

cd "$OPENPI"
export MUJOCO_GL=egl
export PYTHONPATH="$PAR/src:$OPENPI/third_party/libero:$OPENPI/src:$PYTHONPATH"
export HF_HOME=/scratch/ma25m004/latent_repr/hf_home

echo "[par_vla] node=$(hostname) gpu=$CUDA_VISIBLE_DEVICES $(date)"
nvidia-smi --query-gpu=name,memory.free --format=csv,noheader || true

# 1) policy server (background)
echo "[par_vla] starting pi0 server..."
$PY scripts/serve_policy.py --env LIBERO \
    policy:checkpoint --policy.config pi0_libero --policy.dir "$CKPT" \
    > "$OPENPI/par_vla_server.log" 2>&1 &
SERVER_PID=$!

# 2) wait for the server port (model load is ~minutes for a 7GB ckpt)
echo "[par_vla] waiting for server on :8000 ..."
up=0
for i in $(seq 1 180); do
  if (exec 3<>/dev/tcp/127.0.0.1/8000) 2>/dev/null; then up=1; echo "[par_vla] server up after ${i}x5s"; break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "[par_vla] server died; tail log:"; tail -40 "$OPENPI/par_vla_server.log"; exit 1; fi
  sleep 5
done
if [ "$up" != 1 ]; then echo "[par_vla] server never came up; tail log:"; tail -40 "$OPENPI/par_vla_server.log"; kill "$SERVER_PID" 2>/dev/null; exit 1; fi

# 3) PAR-governed client (smoke: a couple of episodes)
echo "[par_vla] running PAR-governed client..."
OPENPI_LIBERO="$OPENPI/examples/libero" $PY "$PAR/experiments/vla/run_par_libero.py" \
    --task-suite-name libero_spatial --num-trials-per-task 1 \
    --workspace-half 0.35 --action-scale 0.05
STATUS=$?

kill "$SERVER_PID" 2>/dev/null
echo "[par_vla] done (client exit $STATUS) $(date)"
exit $STATUS
