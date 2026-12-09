#!/usr/bin/env bash
# Run All-In-One structure analysis for the expanded AI_gen corpus.
#
# Default input:
#   datasets/AI_gen
# Default output:
#   outputs/robustness_v2/structures/AI_gen
#
# Existing JSON files are skipped by default. Use FORCE_RERUN=1 to overwrite
# all structure JSON files.
#
# Usage:
#   bash scripts/structure/launch_allin1_ai_gen.sh
#   GPU_DEVICE=3 FORCE_RERUN=1 bash scripts/structure/launch_allin1_ai_gen.sh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

IMAGE_NAME="${IMAGE_NAME:-jiahang_allin1:latest}"
GPU_DEVICE="${GPU_DEVICE:-3}"
DATASET_HOST_DIR="${DATASET_HOST_DIR:-${PROJECT_ROOT}/datasets/AI_gen}"
OUTPUT_HOST_DIR="${OUTPUT_HOST_DIR:-${PROJECT_ROOT}/outputs/robustness_v2/structures}"
CACHE_HOST_DIR="${CACHE_HOST_DIR:-${HOME}/docker-cache/allin1}"
FORCE_RERUN="${FORCE_RERUN:-0}"
MAX_FILES="${MAX_FILES:-0}"
BATCH_SIZE="${BATCH_SIZE:-1}"
MULTIPROCESS="${MULTIPROCESS:-0}"
BACKGROUND="${BACKGROUND:-1}"
DRY_RUN="${DRY_RUN:-0}"

STATE_DIR="${OUTPUT_HOST_DIR}/.ai_gen_allin1_run"
LOG_DIR="${STATE_DIR}/logs"
LOG_FILE="${LOG_DIR}/allin1.log"
PID_FILE="${STATE_DIR}/run.pid"

if [[ ! -d "${DATASET_HOST_DIR}" ]]; then
  echo "[error] dataset directory not found: ${DATASET_HOST_DIR}" >&2
  exit 1
fi

if [[ ! -d "${PROJECT_ROOT}/docker" ]]; then
  echo "[error] project root does not contain docker/: ${PROJECT_ROOT}" >&2
  exit 1
fi

if [[ -f "${PID_FILE}" ]]; then
  existing_pid="$(cat "${PID_FILE}")"
  if kill -0 "${existing_pid}" 2>/dev/null; then
    echo "[error] All-In-One run already active: pid=${existing_pid}" >&2
    echo "[error] log: ${LOG_FILE}" >&2
    exit 1
  fi
  rm -f "${PID_FILE}"
fi

mkdir -p "${OUTPUT_HOST_DIR}" "${LOG_DIR}" "${CACHE_HOST_DIR}"

relative_project_path() {
  python3 -c \
    'import os, sys; print(os.path.relpath(os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])))' \
    "$1" "${PROJECT_ROOT}"
}

CMD=(
  docker run --rm
  --gpus "device=${GPU_DEVICE}"
  --ipc=host
  --user "$(id -u):$(id -g)"
  -e HOME=/tmp/allin1-home
  -e XDG_CACHE_HOME=/cache
  -e HF_HOME=/cache/huggingface
  -e TORCH_HOME=/cache/torch
  -e MPLCONFIGDIR=/tmp/matplotlib
  -v "${PROJECT_ROOT}:/workspace"
  -v "${CACHE_HOST_DIR}:/cache"
  -w /workspace
  "${IMAGE_NAME}"
  python scripts/structure/run_allin1_server.py
  --input-paths "/workspace/$(relative_project_path "${DATASET_HOST_DIR}")"
  --out-dir "/workspace/$(relative_project_path "${OUTPUT_HOST_DIR}")"
  --device cuda
  --continue-on-error
  --max-files "${MAX_FILES}"
  --batch-size "${BATCH_SIZE}"
  --demix-dir "/workspace/$(relative_project_path "${OUTPUT_HOST_DIR}")/.tmp/demix"
  --spec-dir "/workspace/$(relative_project_path "${OUTPUT_HOST_DIR}")/.tmp/spec"
)

if [[ "${FORCE_RERUN}" == "1" ]]; then
  CMD+=(--overwrite --no-skip-existing-json)
fi

if [[ "${MULTIPROCESS}" == "1" ]]; then
  CMD+=(--multiprocess)
fi

echo "[launch] image=${IMAGE_NAME}"
echo "[launch] gpu=${GPU_DEVICE}"
echo "[launch] dataset=${DATASET_HOST_DIR}"
echo "[launch] output=${OUTPUT_HOST_DIR}/AI_gen"
echo "[launch] cache=${CACHE_HOST_DIR}"
echo "[launch] force_rerun=${FORCE_RERUN} max_files=${MAX_FILES} batch_size=${BATCH_SIZE} multiprocess=${MULTIPROCESS}"
echo "[launch] log=${LOG_FILE}"

if [[ "${DRY_RUN}" == "1" ]]; then
  printf '[dry-run] '
  printf '%q ' "${CMD[@]}"
  printf '\n'
  exit 0
fi

if [[ "${BACKGROUND}" == "1" ]]; then
  printf '%q ' "${CMD[@]}" >"${STATE_DIR}/run.cmd"
  printf '\n' >>"${STATE_DIR}/run.cmd"
  nohup "${CMD[@]}" >"${LOG_FILE}" 2>&1 &
  echo $! >"${PID_FILE}"
  echo "[launch] started in background: pid=$(cat "${PID_FILE}")"
  echo "[launch] follow log: tail -f ${LOG_FILE}"
else
  "${CMD[@]}"
fi
