#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --qos=brainlab-batch
#SBATCH --gres=gpu:h200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00
#SBATCH --signal=B:USR1@3600
#SBATCH --requeue
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err
#SBATCH --open-mode=append

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
run_dir=${1:?Usage: sbatch examples/swe_smith/train.sbatch RUN_DIR [train options]}
shift
mkdir -p -- "$run_dir"
run_dir=$(cd "$run_dir" && pwd -P)
workspace=$(printf '%s' "$run_dir" | sha256sum | cut -c1-16)

export HF_HOME="${SLURM_CACHE_DIR:?Missing node-local Slurm cache}/huggingface"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export GOMAXPROCS=2
state_dir=$(mktemp -d "${SLURM_JOB_SCRATCH:-${TMPDIR:-/tmp}}/arbas-${SLURM_JOB_ID}.XXXXXXXX")
export ARBAS_STOP_FILE="$state_dir/stop-after-step"
if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null; then
    export CUDA_HOME
    CUDA_HOME=$(dirname "$(dirname "$(realpath "$(command -v nvcc)")")")
fi

interrupted=0
trap 'touch -- "$ARBAS_STOP_FILE"; interrupted=1' USR1
srun slurm-docker-session --workspace "arbas-$workspace" -- \
    bash examples/swe_smith/run.sh train --run-dir "$run_dir" "$@" &
trainer_pid=$!
while true; do
    interrupted=0
    wait "$trainer_pid" && status=0 || status=$?
    [[ "$interrupted" == 1 ]] || break
done

if [[ "$status" == 0 && -f "$ARBAS_STOP_FILE" ]] && grep -qx checkpointed "$ARBAS_STOP_FILE"; then
    if ! scontrol requeue "$SLURM_JOB_ID"; then
        printf 'Checkpoint saved under %s/checkpoints. Requeue failed. Resubmit the same sbatch command to resume.\n' \
            "$run_dir" >&2
    fi
fi
exit "$status"
