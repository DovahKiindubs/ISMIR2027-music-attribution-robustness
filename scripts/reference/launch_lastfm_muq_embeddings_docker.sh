#!/usr/bin/env bash
set -euo pipefail

# Docker launcher for Last.fm MuQ structural-segment embeddings.
#
# The defaults mirror scripts/reference/launch_lastfm_clap_structure_label.sh:
#   LASTFM_ROOT=/mnt/Aimir_HD/lastfm
#   audio       = ${LASTFM_ROOT}/audio
#   metadata    = ${LASTFM_ROOT}/metadata
#   structures  = <project>/outputs/lastfm_allin1_struct/lastfm_audio
#
# Example (one GPU):
#   GPU_LIST=6 bash scripts/reference/launch_lastfm_muq_embeddings_docker.sh
#
# Multiple GPUs run independent shards and then merge them into one db cache:
#   GPU_LIST=4,5,6,7 bash scripts/reference/launch_lastfm_muq_embeddings_docker.sh

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

IMAGE_NAME="${IMAGE_NAME:-jiahang_clap_test:latest}"
GPU_LIST="${GPU_LIST:-6}"
LASTFM_ROOT="${LASTFM_ROOT:-/mnt/Aimir_HD/lastfm}"
LASTFM_AUDIO_HOST="${LASTFM_AUDIO_HOST:-${LASTFM_ROOT}/audio}"
LASTFM_METADATA_HOST="${LASTFM_METADATA_HOST:-${LASTFM_ROOT}/metadata}"
LASTFM_STRUCT_HOST="${LASTFM_STRUCT_HOST:-${PROJECT_ROOT}/outputs/lastfm_allin1_struct/lastfm_audio}"
OUT_DIR_HOST="${OUT_DIR_HOST:-${PROJECT_ROOT}/outputs/lastfm_muq_structure_embeddings}"
CACHE_HOST_DIR="${CACHE_HOST_DIR:-${HOME}/docker-cache/muq-test}"

MUQ_MODEL="${MUQ_MODEL:-OpenMuQ/MuQ-large-msd-iter}"
DEVICE="${DEVICE:-cuda}"
TARGET_SR="${TARGET_SR:-24000}"
INCLUDE_LABELS="${INCLUDE_LABELS:-}"
EXCLUDE_LABELS="${EXCLUDE_LABELS:-start,end}"
ARTISTS_METADATA_FIELD="${ARTISTS_METADATA_FIELD:-}"
REBUILD_CACHE="${REBUILD_CACHE:-0}"

DOCKER_MEMORY_LIMIT="${DOCKER_MEMORY_LIMIT:-12g}"
DOCKER_MEMORY_SWAP="${DOCKER_MEMORY_SWAP:-12g}"
DOCKER_CPU_LIMIT="${DOCKER_CPU_LIMIT:-4}"
DOCKER_PIDS_LIMIT="${DOCKER_PIDS_LIMIT:-256}"
DOCKER_SHM_SIZE="${DOCKER_SHM_SIZE:-1g}"

if [[ "${TARGET_SR}" != "24000" ]]; then
    echo "[error] MuQ requires TARGET_SR=24000 (got ${TARGET_SR})" >&2
    exit 1
fi
for path in "${LASTFM_AUDIO_HOST}" "${LASTFM_METADATA_HOST}" "${LASTFM_STRUCT_HOST}"; do
    if [[ ! -d "${path}" ]]; then
        echo "[error] required directory not found: ${path}" >&2
        exit 1
    fi
done
mkdir -p "${OUT_DIR_HOST}"

IFS=',' read -r -a GPUS <<<"${GPU_LIST}"
NUM_SHARDS="${#GPUS[@]}"
if [[ "${NUM_SHARDS}" -lt 1 || -z "${GPU_LIST//[[:space:]]/}" ]]; then
    echo "[error] GPU_LIST must contain at least one GPU id" >&2
    exit 1
fi

# The output directory is in the checked-out project so that /workspace can
# expose both the script and the generated cache to the container.
OUT_REL="$(realpath --relative-to="${PROJECT_ROOT}" "${OUT_DIR_HOST}")"
CONTAINER_OUT_DIR="/workspace/${OUT_REL}"
CONTAINER_DB_CACHE_DIR="${CONTAINER_OUT_DIR}/db_label_cache"
CONTAINER_ARTISTS_DIR="/datasets/lastfm_audio"
CONTAINER_STRUCT_DIR="/datasets/lastfm_struct"
CONTAINER_METADATA_DIR="/datasets/lastfm_metadata"

STATE_DIR="${OUT_DIR_HOST}/.muq_lastfm_run"
LOG_DIR="${STATE_DIR}/logs"
PID_DIR="${STATE_DIR}/pids"
CMD_DIR="${STATE_DIR}/cmds"
PID_FILE="${STATE_DIR}/run.pid"
RUN_ENV="${STATE_DIR}/run.env"
ARGS_FILE="${STATE_DIR}/extra_args.txt"
SUPERVISOR_FILE="${STATE_DIR}/run_supervisor.sh"
LOG_FILE="${LOG_DIR}/supervisor.log"

if [[ -f "${PID_FILE}" ]]; then
    old_pid="$(cat "${PID_FILE}")"
    if kill -0 "${old_pid}" 2>/dev/null; then
        echo "[error] an existing MuQ Last.fm run is active: pid=${old_pid}" >&2
        exit 1
    fi
fi

rm -rf "${STATE_DIR}"
mkdir -p "${OUT_DIR_HOST}" "${LOG_DIR}" "${PID_DIR}" "${CMD_DIR}" "${CACHE_HOST_DIR}"
if [[ "${REBUILD_CACHE}" == "1" ]]; then
    # Remove the shared cache once, before parallel shards start.  Passing
    # --rebuild-cache to every worker would make them race while deleting the
    # same directory.
    rm -rf "${OUT_DIR_HOST}/db_label_cache"
fi
: >"${ARGS_FILE}"
if [[ "$#" -gt 0 ]]; then
    printf '%s\n' "$@" >"${ARGS_FILE}"
fi

RUN_ID="$(date +%s)"
CONTAINER_PREFIX="muq-lastfm-${USER}-${RUN_ID}"

cat >"${RUN_ENV}" <<EOF_ENV
IMAGE_NAME="${IMAGE_NAME}"
GPU_LIST="${GPU_LIST}"
NUM_SHARDS="${NUM_SHARDS}"
LASTFM_ROOT="${LASTFM_ROOT}"
LASTFM_AUDIO_HOST="${LASTFM_AUDIO_HOST}"
LASTFM_METADATA_HOST="${LASTFM_METADATA_HOST}"
LASTFM_STRUCT_HOST="${LASTFM_STRUCT_HOST}"
OUT_DIR_HOST="${OUT_DIR_HOST}"
CACHE_HOST_DIR="${CACHE_HOST_DIR}"
MUQ_MODEL="${MUQ_MODEL}"
DEVICE="${DEVICE}"
TARGET_SR="${TARGET_SR}"
INCLUDE_LABELS="${INCLUDE_LABELS}"
EXCLUDE_LABELS="${EXCLUDE_LABELS}"
ARTISTS_METADATA_FIELD="${ARTISTS_METADATA_FIELD}"
REBUILD_CACHE="${REBUILD_CACHE}"
DOCKER_MEMORY_LIMIT="${DOCKER_MEMORY_LIMIT}"
DOCKER_MEMORY_SWAP="${DOCKER_MEMORY_SWAP}"
DOCKER_CPU_LIMIT="${DOCKER_CPU_LIMIT}"
DOCKER_PIDS_LIMIT="${DOCKER_PIDS_LIMIT}"
DOCKER_SHM_SIZE="${DOCKER_SHM_SIZE}"
PROJECT_ROOT="${PROJECT_ROOT}"
CONTAINER_OUT_DIR="${CONTAINER_OUT_DIR}"
CONTAINER_DB_CACHE_DIR="${CONTAINER_DB_CACHE_DIR}"
CONTAINER_ARTISTS_DIR="${CONTAINER_ARTISTS_DIR}"
CONTAINER_STRUCT_DIR="${CONTAINER_STRUCT_DIR}"
CONTAINER_METADATA_DIR="${CONTAINER_METADATA_DIR}"
CONTAINER_PREFIX="${CONTAINER_PREFIX}"
STATE_DIR="${STATE_DIR}"
LOG_DIR="${LOG_DIR}"
PID_DIR="${PID_DIR}"
CMD_DIR="${CMD_DIR}"
ARGS_FILE="${ARGS_FILE}"
LOG_FILE="${LOG_FILE}"
START_TS="$(date +%s)"
EOF_ENV

cat >"${SUPERVISOR_FILE}" <<'EOF_SUPERVISOR'
#!/usr/bin/env bash
set -euo pipefail
source "${RUN_ENV}"
mapfile -t EXTRA_ARGS <"${ARGS_FILE}"
IFS=',' read -r -a GPUS <<<"${GPU_LIST}"

COMMON_DOCKER_ARGS=(
    run --rm
    --memory "${DOCKER_MEMORY_LIMIT}"
    --memory-swap "${DOCKER_MEMORY_SWAP}"
    --cpus "${DOCKER_CPU_LIMIT}"
    --pids-limit "${DOCKER_PIDS_LIMIT}"
    --shm-size "${DOCKER_SHM_SIZE}"
    --user "$(id -u):$(id -g)"
    -e HOME=/tmp/muq-home
    -e XDG_CACHE_HOME=/cache
    -e HF_HOME=/cache/huggingface
    -e TORCH_HOME=/cache/torch
    -e MPLCONFIGDIR=/tmp/matplotlib
    -v "${PROJECT_ROOT}:/workspace"
    -v "${LASTFM_AUDIO_HOST}:${CONTAINER_ARTISTS_DIR}:ro"
    -v "${LASTFM_STRUCT_HOST}:${CONTAINER_STRUCT_DIR}:ro"
    -v "${LASTFM_METADATA_HOST}:${CONTAINER_METADATA_DIR}:ro"
    -v "${CACHE_HOST_DIR}:/cache"
    -w /workspace
)

BASE_ARGS=(
    python -m music_attribution.reference.extract_muq
    --artists-dir "${CONTAINER_ARTISTS_DIR}"
    --artists-struct-root "${CONTAINER_STRUCT_DIR}"
    --artists-metadata-root "${CONTAINER_METADATA_DIR}"
    --out-dir "${CONTAINER_OUT_DIR}"
    --model "${MUQ_MODEL}"
    --device "${DEVICE}"
    --target-sr "${TARGET_SR}"
    --include-labels "${INCLUDE_LABELS}"
    --exclude-labels "${EXCLUDE_LABELS}"
)
if [[ -n "${ARTISTS_METADATA_FIELD}" ]]; then
    BASE_ARGS+=(--artists-metadata-field "${ARTISTS_METADATA_FIELD}")
fi
# The parent launcher deletes the shared cache once when REBUILD_CACHE=1.
# Do not pass --rebuild-cache to every worker, otherwise parallel workers
# would race while deleting the same cache directory.
for arg in "${EXTRA_ARGS[@]}"; do
    [[ -n "${arg}" ]] && BASE_ARGS+=("${arg}")
done

write_cmd() {
    local file="$1"; shift
    printf '%q ' "$@" >"${file}"
    printf '\n' >>"${file}"
}

failed=0
for idx in "${!GPUS[@]}"; do
    gpu="${GPUS[$idx]}"
    name="db_shard_${idx}_gpu_${gpu}"
    log="${LOG_DIR}/${name}.log"
    pid_file="${PID_DIR}/${name}.pid"
    cmd_file="${CMD_DIR}/${name}.cmd"
    cmd=(docker "${COMMON_DOCKER_ARGS[@]}" --gpus "device=${gpu}" --name "${CONTAINER_PREFIX}-${name}" "${IMAGE_NAME}" "${BASE_ARGS[@]}" --num-shards "${NUM_SHARDS}" --shard-index "${idx}" --shard-cache-name "${name}")
    write_cmd "${cmd_file}" "${cmd[@]}"
    echo "[worker] starting ${name} gpu=${gpu} log=${log}"
    "${cmd[@]}" >"${log}" 2>&1 &
    echo $! >"${pid_file}"
done

for pid_file in "${PID_DIR}"/db_shard_*.pid; do
    pid="$(cat "${pid_file}")"
    if ! wait "${pid}"; then
        echo "[error] worker failed: ${pid_file}" >&2
        failed=1
    fi
done
if [[ "${failed}" != "0" ]]; then
    exit 1
fi

echo "[phase] merging shard caches"
merge_cmd=(docker "${COMMON_DOCKER_ARGS[@]}" --name "${CONTAINER_PREFIX}-merge" "${IMAGE_NAME}" python -c "from pathlib import Path; from music_attribution.reference.muq import merge_artist_label_cache_shards; merge_artist_label_cache_shards(Path('${CONTAINER_DB_CACHE_DIR}'))")
write_cmd "${CMD_DIR}/merge.cmd" "${merge_cmd[@]}"
"${merge_cmd[@]}" >"${LOG_DIR}/merge.log" 2>&1
echo "[done] MuQ Last.fm cache merged at ${CONTAINER_DB_CACHE_DIR}"
EOF_SUPERVISOR

chmod +x "${SUPERVISOR_FILE}"
export RUN_ENV
nohup bash "${SUPERVISOR_FILE}" >"${LOG_FILE}" 2>&1 &
echo $! >"${PID_FILE}"

echo "[launch] image=${IMAGE_NAME}"
echo "[launch] gpu_list=${GPU_LIST} (shards=${NUM_SHARDS})"
echo "[launch] lastfm_audio=${LASTFM_AUDIO_HOST}"
echo "[launch] lastfm_struct=${LASTFM_STRUCT_HOST}"
echo "[launch] lastfm_metadata=${LASTFM_METADATA_HOST}"
echo "[launch] output=${OUT_DIR_HOST}"
echo "[launch] log=${LOG_FILE}"
echo "[launch] done; follow with: tail -f '${LOG_FILE}'"
