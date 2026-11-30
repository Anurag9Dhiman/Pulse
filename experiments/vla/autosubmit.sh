#!/bin/bash
# Single owner of the project's GPU jobs. Runs each manifest entry in order:
# submit -> monitor -> validate result -> retry with a rendering fallback
# (egl/osmesa/glx) up to MAX_RETRIES -> move to the next job. Idempotent:
# reuses an in-flight job with the same name instead of double-submitting.
# A job whose sbatch does not exist yet is skipped (its driver is pending),
# so appending it later is all that's needed. Run in the background.
set -u
PAR=/home/ma25m004/Pulse
RUNDIR=/scratch/ma25m004/latent_repr/runs
STATUS=$RUNDIR/autosubmit.status
MAX_RETRIES=3
GL=(egl osmesa glx)

# Manifest: name | job-name(in squeue) | sbatch | result-json-to-validate
MANIFEST=(
  "pi0|par_vla|$PAR/experiments/vla/run_par_libero.sbatch|$PAR/experiments/results/exp31_par_vla_libero.json"
  "smolvla|par_vla_smol|$PAR/experiments/vla/run_par_smolvla.sbatch|$PAR/experiments/results/exp32_par_vla_smolvla.json"
)

log(){ echo "[$(date +%F_%H:%M:%S)] $*" | tee -a "$STATUS"; }

harvest_videos(){  # $1 = job name; collect rollout MP4s and make GIFs for the paper
  local name="$1" vdir="$PAR/paper/figures/vla_videos"
  local n; n=$(ls "$vdir"/*.mp4 2>/dev/null | wc -l)
  [ "$n" -gt 0 ] || { log "[$name] harvest: no videos at $vdir"; return 0; }
  log "[$name] harvest: $n rollout video(s) in $vdir"
  if command -v ffmpeg >/dev/null 2>&1; then
    for f in "$vdir"/*.mp4; do
      g="${f%.mp4}.gif"; [ -f "$g" ] && continue
      ffmpeg -y -loglevel error -i "$f" -vf "fps=10,scale=320:-1:flags=lanczos" "$g" 2>/dev/null \
        && log "[$name] gif: $(basename "$g")"
    done
  else
    log "[$name] harvest: ffmpeg absent; MP4s kept (convert to GIF later)"
  fi
}
: > "$STATUS"; log "autosubmit started; ${#MANIFEST[@]} jobs"

run_job(){  # name jobname sbatch result
  local name="$1" jobname="$2" sbatch="$3" result="$4"
  [ -f "$sbatch" ] || { log "[$name] SKIP: no sbatch yet ($sbatch)"; return 0; }
  local attempt=1 job
  job=$(squeue -u "$USER" -h -o "%i %j" | awk -v j="$jobname" '$2==j{print $1; exit}')
  [ -n "$job" ] && log "[$name] reusing in-flight job $job" || { job=$(sbatch --parsable "$sbatch"); log "[$name] submitted $job (egl)"; }
  while [ "$attempt" -le "$MAX_RETRIES" ]; do
    log "[$name] waiting on $job (attempt $attempt)"
    while squeue -j "$job" -h 2>/dev/null | grep -q .; do sleep 30; done
    if [ -f "$result" ] && grep -q '"par_stats"' "$result" 2>/dev/null; then
      log "[$name] SUCCESS: $result"; grep -E '"interception_rate"|"n_intercepted"|"outcome_counts"' "$result" | sed 's/^/   /' | tee -a "$STATUS"
      harvest_videos "$name"
      return 0
    fi
    log "[$name] no valid result; tail:"; tail -12 "$RUNDIR/${jobname}_${job}.out" 2>/dev/null | sed 's/^/   /' | tee -a "$STATUS"
    local gl="${GL[$attempt]:-glx}"; attempt=$((attempt+1))
    [ "$attempt" -le "$MAX_RETRIES" ] || { log "[$name] EXHAUSTED retries"; return 1; }
    sed "s/MUJOCO_GL=egl/MUJOCO_GL=$gl/" "$sbatch" > "$RUNDIR/${jobname}_${gl}.sbatch"
    job=$(sbatch --parsable "$RUNDIR/${jobname}_${gl}.sbatch"); log "[$name] retry -> $job (MUJOCO_GL=$gl)"
  done
}

rc=0
for entry in "${MANIFEST[@]}"; do
  IFS='|' read -r name jobname sbatch result <<< "$entry"
  run_job "$name" "$jobname" "$sbatch" "$result" || rc=1
done
/home/ma25m004/Pulse/experiments/aggregate_results.py >/dev/null 2>&1; /scratch/ma25m004/latent_repr/envs/openpi/bin/python /home/ma25m004/Pulse/experiments/aggregate_results.py 2>&1 | sed "s/^/   /" | tee -a "$STATUS"
log "autosubmit finished (rc=$rc)"
exit $rc
