#!/usr/bin/env bash
set -euo pipefail

# Defaults (can be overridden via environment variables)
REQUIRED_GPUS="${REQUIRED_GPUS:-2}"
MIN_FREE_MB="${MIN_FREE_MB:-20000}"
SLEEP_SECS="${SLEEP_SECS:-60}"
LOG_FILE="${LOG_FILE:-logs/gpu_queue.log}"

mkdir -p "$(dirname "${LOG_FILE}")"
exec > >(tee -a "${LOG_FILE}") 2>&1

notify_user() {
  local msg="$1"
  if command -v notify-send >/dev/null 2>&1; then
    notify-send "GPU Queue" "${msg}" || true
  fi
  # Always emit a terminal bell and readable message as a fallback.
  printf '\a\n[NOTIFY] %s\n' "${msg}"
}

# Training command (customize if needed)
CMD=(torchrun --nnodes 1 --nproc_per_node 2 run.py args/numinamath_coconut.yaml)

echo "Waiting for ${REQUIRED_GPUS} GPU(s) with >= ${MIN_FREE_MB} MiB free..."
echo "Check interval: ${SLEEP_SECS}s"
echo "Command: ${CMD[*]}"
echo "Logging to: ${LOG_FILE}"

while true; do
  # Query free memory per GPU in MiB (one value per line)
  mapfile -t FREE_MEM < <(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)

  available=0
  status=()
  for i in "${!FREE_MEM[@]}"; do
    mem="${FREE_MEM[$i]}"
    status+=("GPU${i}:${mem}MiB")
    if [ "${mem}" -ge "${MIN_FREE_MB}" ]; then
      available=$((available + 1))
    fi
  done

  echo "[$(date '+%F %T')] ${status[*]} | qualified=${available}/${#FREE_MEM[@]}"

  if [ "${available}" -ge "${REQUIRED_GPUS}" ]; then
    echo "Enough GPU memory is available. Launching training..."
    notify_user "GPU threshold met. Starting training now."
    exec "${CMD[@]}"
  fi

  sleep "${SLEEP_SECS}"
done
