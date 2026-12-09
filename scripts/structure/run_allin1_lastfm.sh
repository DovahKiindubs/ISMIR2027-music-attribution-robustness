#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

IMAGE_NAME="${IMAGE_NAME:-jiahang_allin1:latest}"
GPU_DEVICE="${GPU_DEVICE:-1}"
DATASET_HOST_DIR="${DATASET_HOST_DIR:-/mnt/Aimir_HD/lastfm/audio}"
OUTPUT_HOST_DIR="${OUTPUT_HOST_DIR:-${PROJECT_ROOT}/outputs/lastfm_allin1_struct}"
CACHE_HOST_DIR="${CACHE_HOST_DIR:-${HOME}/docker-cache/allin1}"
FORCE_RERUN="${FORCE_RERUN:-0}"
MAX_FILES="${MAX_FILES:-100}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_SHARDS="${NUM_SHARDS:-1}"
SHARD_INDEX="${SHARD_INDEX:-0}"
MULTIPROCESS="${MULTIPROCESS:-1}"

CONTAINER_DATASET_DIR="/datasets/lastfm_audio"
CONTAINER_OUTPUT_DIR="/outputs/allin1_struct_lastfm"
CONTAINER_TMP_ROOT_DIR="${CONTAINER_OUTPUT_DIR}/.tmp/shard_${SHARD_INDEX}"
CONTAINER_DEMIX_DIR="${CONTAINER_TMP_ROOT_DIR}/demix"
CONTAINER_SPEC_DIR="${CONTAINER_TMP_ROOT_DIR}/spec"

if [[ ! -d "${DATASET_HOST_DIR}" ]]; then
    echo "[error] dataset directory not found: ${DATASET_HOST_DIR}" >&2
    exit 1
fi

mkdir -p "${CACHE_HOST_DIR}" "${OUTPUT_HOST_DIR}"

SCRIPT_ARGS=(
    --input-paths "${CONTAINER_DATASET_DIR}"
    --out-dir "${CONTAINER_OUTPUT_DIR}"
    --device cuda
    --continue-on-error
    --max-files "${MAX_FILES}"
    --batch-size "${BATCH_SIZE}"
    --num-shards "${NUM_SHARDS}"
    --shard-index "${SHARD_INDEX}"
    --demix-dir "${CONTAINER_DEMIX_DIR}"
    --spec-dir "${CONTAINER_SPEC_DIR}"
)

if [[ "${FORCE_RERUN}" == "1" ]]; then
    SCRIPT_ARGS+=(--overwrite --no-skip-existing-json)
fi

if [[ "${MULTIPROCESS}" == "1" ]]; then
    SCRIPT_ARGS+=(--multiprocess)
fi

if [[ "$#" -gt 0 ]]; then
    SCRIPT_ARGS+=("$@")
fi

echo "[allin1-lastfm] image=${IMAGE_NAME}"
echo "[allin1-lastfm] gpu=${GPU_DEVICE}"
echo "[allin1-lastfm] dataset=${DATASET_HOST_DIR}"
echo "[allin1-lastfm] output=${OUTPUT_HOST_DIR}"
echo "[allin1-lastfm] cache=${CACHE_HOST_DIR}"
echo "[allin1-lastfm] force_rerun=${FORCE_RERUN}"
echo "[allin1-lastfm] max_files=${MAX_FILES}"
echo "[allin1-lastfm] batch_size=${BATCH_SIZE}"
echo "[allin1-lastfm] num_shards=${NUM_SHARDS}"
echo "[allin1-lastfm] shard_index=${SHARD_INDEX}"
echo "[allin1-lastfm] multiprocess=${MULTIPROCESS}"
echo "[allin1-lastfm] demix_dir=${CONTAINER_DEMIX_DIR}"
echo "[allin1-lastfm] spec_dir=${CONTAINER_SPEC_DIR}"

docker run --rm \
    --gpus "device=${GPU_DEVICE}" \
    --ipc=host \
    --user "$(id -u):$(id -g)" \
    -e HOME=/tmp/allin1-home \
    -e XDG_CACHE_HOME=/cache \
    -e HF_HOME=/cache/huggingface \
    -e TORCH_HOME=/cache/torch \
    -e MPLCONFIGDIR=/tmp/matplotlib \
    -v "${PROJECT_ROOT}:/workspace" \
    -v "${DATASET_HOST_DIR}:${CONTAINER_DATASET_DIR}:ro" \
    -v "${OUTPUT_HOST_DIR}:${CONTAINER_OUTPUT_DIR}" \
    -v "${CACHE_HOST_DIR}:/cache" \
    -w /workspace \
    "${IMAGE_NAME}" \
    python scripts/structure/run_allin1_server.py \
    "${SCRIPT_ARGS[@]}"
