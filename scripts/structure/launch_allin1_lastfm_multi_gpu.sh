#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

IMAGE_NAME="${IMAGE_NAME:-jiahang_allin1:latest}"
GPU_LIST="${GPU_LIST:-6}"
DATASET_HOST_DIR="${DATASET_HOST_DIR:-/mnt/Aimir_HD/lastfm/audio}"
OUTPUT_HOST_DIR="${OUTPUT_HOST_DIR:-${PROJECT_ROOT}/outputs/lastfm_allin1_struct}"
CACHE_HOST_DIR="${CACHE_HOST_DIR:-${HOME}/docker-cache/allin1}"
FORCE_RERUN="${FORCE_RERUN:-0}"
MAX_FILES="${MAX_FILES:-0}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MULTIPROCESS="${MULTIPROCESS:-0}"

IFS=',' read -r -a GPUS <<<"${GPU_LIST}"
NUM_SHARDS="${#GPUS[@]}"

if [[ "${NUM_SHARDS}" -lt 1 ]]; then
  echo "[error] GPU_LIST is empty" >&2
  exit 1
fi

if [[ ! -d "${DATASET_HOST_DIR}" ]]; then
  echo "[error] dataset directory not found: ${DATASET_HOST_DIR}" >&2
  exit 1
fi

STATE_DIR="${OUTPUT_HOST_DIR}/.allin1_lastfm_run"
LOG_DIR="${STATE_DIR}/logs"
PID_DIR="${STATE_DIR}/pids"
mkdir -p "${OUTPUT_HOST_DIR}" "${LOG_DIR}" "${PID_DIR}" "${CACHE_HOST_DIR}"

for pid_file in "${PID_DIR}"/*.pid; do
  [[ -e "${pid_file}" ]] || continue
  pid="$(cat "${pid_file}")"
  if kill -0 "${pid}" 2>/dev/null; then
    echo "[error] existing worker is still running: pid=${pid} file=${pid_file}" >&2
    echo "Stop it first or remove stale pid files under ${PID_DIR}" >&2
    exit 1
  fi
done

# Previous runs may leave stopped pid files or logs behind, which confuses monitoring
# after changing GPU assignments. At this point we already verified no worker is alive.
rm -f "${PID_DIR}"/*.pid "${LOG_DIR}"/*.log

TOTAL_FILES="$(find "${DATASET_HOST_DIR}" -type f \( \
  -iname '*.wav' -o \
  -iname '*.mp3' -o \
  -iname '*.flac' -o \
  -iname '*.ogg' -o \
  -iname '*.m4a' -o \
  -iname '*.aac' -o \
  -iname '*.aif' -o \
  -iname '*.aiff' -o \
  -iname '*.wma' \
  \) | wc -l | tr -d ' ')"

INITIAL_JSON_COUNT="$(find "${OUTPUT_HOST_DIR}" -type f -name '*.json' | wc -l | tr -d ' ')"

cat >"${STATE_DIR}/run.env" <<EOF
IMAGE_NAME=${IMAGE_NAME}
GPU_LIST=${GPU_LIST}
DATASET_HOST_DIR=${DATASET_HOST_DIR}
OUTPUT_HOST_DIR=${OUTPUT_HOST_DIR}
CACHE_HOST_DIR=${CACHE_HOST_DIR}
FORCE_RERUN=${FORCE_RERUN}
MAX_FILES=${MAX_FILES}
BATCH_SIZE=${BATCH_SIZE}
MULTIPROCESS=${MULTIPROCESS}
NUM_SHARDS=${NUM_SHARDS}
TOTAL_FILES=${TOTAL_FILES}
INITIAL_JSON_COUNT=${INITIAL_JSON_COUNT}
START_TS=$(date +%s)
EOF

echo "[launch] image=${IMAGE_NAME}"
echo "[launch] dataset=${DATASET_HOST_DIR}"
echo "[launch] output=${OUTPUT_HOST_DIR}"
echo "[launch] gpus=${GPU_LIST}"
echo "[launch] total_files=${TOTAL_FILES}"
echo "[launch] initial_json_count=${INITIAL_JSON_COUNT}"
echo "[launch] batch_size=${BATCH_SIZE}"
echo "[launch] multiprocess=${MULTIPROCESS}"

for shard_index in "${!GPUS[@]}"; do
  gpu="${GPUS[$shard_index]}"
  log_file="${LOG_DIR}/shard_${shard_index}_gpu_${gpu}.log"
  pid_file="${PID_DIR}/shard_${shard_index}_gpu_${gpu}.pid"

  echo "[launch] shard=${shard_index}/${NUM_SHARDS} gpu=${gpu} log=${log_file}"

  nohup env \
    IMAGE_NAME="${IMAGE_NAME}" \
    GPU_DEVICE="${gpu}" \
    DATASET_HOST_DIR="${DATASET_HOST_DIR}" \
    OUTPUT_HOST_DIR="${OUTPUT_HOST_DIR}" \
    CACHE_HOST_DIR="${CACHE_HOST_DIR}" \
    FORCE_RERUN="${FORCE_RERUN}" \
    MAX_FILES="${MAX_FILES}" \
    BATCH_SIZE="${BATCH_SIZE}" \
    NUM_SHARDS="${NUM_SHARDS}" \
    SHARD_INDEX="${shard_index}" \
    MULTIPROCESS="${MULTIPROCESS}" \
    bash "${PROJECT_ROOT}/scripts/structure/run_allin1_lastfm.sh" \
    >"${log_file}" 2>&1 &

  echo $! >"${pid_file}"
done

echo "[launch] done. monitor with:"
echo "bash scripts/structure/monitor_allin1_lastfm.sh"
