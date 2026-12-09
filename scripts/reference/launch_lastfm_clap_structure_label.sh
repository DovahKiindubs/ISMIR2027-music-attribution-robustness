#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

IMAGE_NAME="${IMAGE_NAME:-jiahang_clap_test:latest}"
GPU_DEVICE="${GPU_DEVICE:-6}"
GPU_LIST="${GPU_LIST:-${GPU_DEVICE}}"
GPU_LIST="$(printf '%s' "${GPU_LIST}" | tr -d '[:space:]')"
if [[ -z "${GPU_LIST}" ]]; then
  echo "[error] GPU_LIST resolved to empty" >&2
  exit 1
fi
IFS=',' read -r -a GPUS <<<"${GPU_LIST}"
NUM_SHARDS="${#GPUS[@]}"
QUERY_GPU_DEVICE="${QUERY_GPU_DEVICE:-${GPUS[0]}}"

LASTFM_ROOT="${LASTFM_ROOT:-/mnt/Aimir_HD/lastfm}"
CACHE_HOST_DIR="${CACHE_HOST_DIR:-${HOME}/docker-cache/clap-test}"
OUT_DIR_HOST="${OUT_DIR_HOST:-${PROJECT_ROOT}/outputs/ai_gen_vs_lastfm_clap_structure_label}"
TARGET_SR="${TARGET_SR:-48000}"
TOP_K_MATCHES="${TOP_K_MATCHES:-20}"
REBUILD_CACHE="${REBUILD_CACHE:-0}"
ARTISTS_METADATA_FIELD="${ARTISTS_METADATA_FIELD:-}"
DEVICE="${DEVICE:-cuda}"
UNSAFE_WEIGHTS="${UNSAFE_WEIGHTS:-1}"
DOCKER_MEMORY_LIMIT="${DOCKER_MEMORY_LIMIT:-12g}"
DOCKER_MEMORY_SWAP="${DOCKER_MEMORY_SWAP:-12g}"
DOCKER_CPU_LIMIT="${DOCKER_CPU_LIMIT:-4}"
DOCKER_PIDS_LIMIT="${DOCKER_PIDS_LIMIT:-256}"
DOCKER_SHM_SIZE="${DOCKER_SHM_SIZE:-1g}"

CONTAINER_AI_DIR="/workspace/datasets/AI_gen"
CONTAINER_AI_STRUCT_ROOT="/workspace/outputs/allin1_struct/AI_gen"
CONTAINER_ARTISTS_DIR="${LASTFM_ROOT}/audio"
CONTAINER_ARTISTS_STRUCT_ROOT="/workspace/outputs/lastfm_allin1_struct/lastfm_audio"
CONTAINER_ARTISTS_METADATA_ROOT="${LASTFM_ROOT}/metadata"
CONTAINER_OUT_DIR="/workspace/outputs/ai_gen_vs_lastfm_clap_structure_label"
CONTAINER_DB_CACHE_DIR="${CONTAINER_OUT_DIR}/db_label_cache"

STATE_DIR="${OUT_DIR_HOST}/.clap_lastfm_run"
LOG_DIR="${STATE_DIR}/logs"
PID_DIR="${STATE_DIR}/pids"
CMD_DIR="${STATE_DIR}/cmds"
PID_FILE="${STATE_DIR}/run.pid"
RUN_ENV="${STATE_DIR}/run.env"
CMD_FILE="${STATE_DIR}/run.cmd"
ARGS_FILE="${STATE_DIR}/extra_args.txt"
SUPERVISOR_FILE="${STATE_DIR}/run_supervisor.sh"
LOG_FILE="${LOG_DIR}/supervisor.log"

if [[ -f "${PID_FILE}" ]]; then
  existing_pid="$(cat "${PID_FILE}")"
  if kill -0 "${existing_pid}" 2>/dev/null; then
    echo "[error] existing CLAP run is still active: pid=${existing_pid}" >&2
    echo "Stop it first or remove stale pid file: ${PID_FILE}" >&2
    exit 1
  fi
fi

rm -rf "${STATE_DIR}"
mkdir -p "${OUT_DIR_HOST}" "${LOG_DIR}" "${PID_DIR}" "${CMD_DIR}" "${CACHE_HOST_DIR}"

: >"${ARGS_FILE}"
if [[ "$#" -gt 0 ]]; then
  printf '%s\n' "$@" >"${ARGS_FILE}"
fi

RUN_ID="$(date +%s)"
CONTAINER_PREFIX="clap-lastfm-${USER}-${RUN_ID}"

cat >"${RUN_ENV}" <<EOF_RUN_ENV
IMAGE_NAME=${IMAGE_NAME}
GPU_DEVICE=${GPU_DEVICE}
GPU_LIST=${GPU_LIST}
NUM_SHARDS=${NUM_SHARDS}
QUERY_GPU_DEVICE=${QUERY_GPU_DEVICE}
LASTFM_ROOT=${LASTFM_ROOT}
CACHE_HOST_DIR=${CACHE_HOST_DIR}
OUT_DIR_HOST=${OUT_DIR_HOST}
TARGET_SR=${TARGET_SR}
TOP_K_MATCHES=${TOP_K_MATCHES}
REBUILD_CACHE=${REBUILD_CACHE}
ARTISTS_METADATA_FIELD=${ARTISTS_METADATA_FIELD}
DEVICE=${DEVICE}
UNSAFE_WEIGHTS=${UNSAFE_WEIGHTS}
DOCKER_MEMORY_LIMIT=${DOCKER_MEMORY_LIMIT}
DOCKER_MEMORY_SWAP=${DOCKER_MEMORY_SWAP}
DOCKER_CPU_LIMIT=${DOCKER_CPU_LIMIT}
DOCKER_PIDS_LIMIT=${DOCKER_PIDS_LIMIT}
DOCKER_SHM_SIZE=${DOCKER_SHM_SIZE}
PROJECT_ROOT=${PROJECT_ROOT}
CONTAINER_PREFIX=${CONTAINER_PREFIX}
CONTAINER_AI_DIR=${CONTAINER_AI_DIR}
CONTAINER_AI_STRUCT_ROOT=${CONTAINER_AI_STRUCT_ROOT}
CONTAINER_ARTISTS_DIR=${CONTAINER_ARTISTS_DIR}
CONTAINER_ARTISTS_STRUCT_ROOT=${CONTAINER_ARTISTS_STRUCT_ROOT}
CONTAINER_ARTISTS_METADATA_ROOT=${CONTAINER_ARTISTS_METADATA_ROOT}
CONTAINER_OUT_DIR=${CONTAINER_OUT_DIR}
CONTAINER_DB_CACHE_DIR=${CONTAINER_DB_CACHE_DIR}
STATE_DIR=${STATE_DIR}
LOG_DIR=${LOG_DIR}
PID_DIR=${PID_DIR}
CMD_DIR=${CMD_DIR}
LOG_FILE=${LOG_FILE}
ARGS_FILE=${ARGS_FILE}
START_TS=$(date +%s)
EOF_RUN_ENV

cat >"${SUPERVISOR_FILE}" <<'EOF_SUPERVISOR'
#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

source "${RUN_ENV}"
mapfile -t EXTRA_ARGS < "${ARGS_FILE}"
EXTRA_ARGS_CLEAN=()
for arg in "${EXTRA_ARGS[@]}"; do
    if [[ -n "${arg}" ]]; then
        EXTRA_ARGS_CLEAN+=("${arg}")
    fi
done
IFS=',' read -r -a GPUS <<< "${GPU_LIST}"

COMMON_DOCKER_ARGS=(
    run
    --rm
    --memory "${DOCKER_MEMORY_LIMIT}"
    --memory-swap "${DOCKER_MEMORY_SWAP}"
    --cpus "${DOCKER_CPU_LIMIT}"
    --pids-limit "${DOCKER_PIDS_LIMIT}"
    --shm-size "${DOCKER_SHM_SIZE}"
    --user "$(id -u):$(id -g)"
    -e HOME=/tmp/clap-home
    -e XDG_CACHE_HOME=/cache
    -e HF_HOME=/cache/huggingface
    -e TORCH_HOME=/cache/torch
    -e MPLCONFIGDIR=/tmp/matplotlib
    -v "${PROJECT_ROOT}:/workspace"
    -v "${LASTFM_ROOT}:${LASTFM_ROOT}:ro"
    -v "${CACHE_HOST_DIR}:/cache"
    -w /workspace
)

PY_BASE_ARGS=(
    python -m music_attribution.reference.clap
    --ai-dir "${CONTAINER_AI_DIR}"
    --ai-struct-root "${CONTAINER_AI_STRUCT_ROOT}"
    --artists-dir "${CONTAINER_ARTISTS_DIR}"
    --artists-struct-root "${CONTAINER_ARTISTS_STRUCT_ROOT}"
    --artists-metadata-root "${CONTAINER_ARTISTS_METADATA_ROOT}"
    --out-dir "${CONTAINER_OUT_DIR}"
    --db-cache-dir "${CONTAINER_DB_CACHE_DIR}"
    --device "${DEVICE}"
    --target-sr "${TARGET_SR}"
    --top-k-matches "${TOP_K_MATCHES}"
)

if [[ -n "${ARTISTS_METADATA_FIELD}" ]]; then
    PY_BASE_ARGS+=(--artists-metadata-field "${ARTISTS_METADATA_FIELD}")
fi
if [[ "${UNSAFE_WEIGHTS}" == "1" ]]; then
    PY_BASE_ARGS+=(--unsafe-weights)
fi
if [[ ${#EXTRA_ARGS_CLEAN[@]} -gt 0 ]]; then
    PY_BASE_ARGS+=("${EXTRA_ARGS_CLEAN[@]}")
fi

write_cmd() {
    local out_file="$1"
    shift
    printf '%q ' "$@" > "${out_file}"
    printf '\n' >> "${out_file}"
}

run_db_shards() {
    echo "[phase] build_db start num_shards=${NUM_SHARDS} gpu_list=${GPU_LIST}"
    local idx gpu worker_name container_name worker_log worker_pid cmd_file
    for idx in "${!GPUS[@]}"; do
        gpu="${GPUS[$idx]}"
        worker_name="db_shard_${idx}_gpu_${gpu}"
        container_name="${CONTAINER_PREFIX}-db-s${idx}-g${gpu}"
        worker_log="${LOG_DIR}/${worker_name}.log"
        worker_pid="${PID_DIR}/${worker_name}.pid"
        cmd_file="${CMD_DIR}/${worker_name}.cmd"
        cmd=(docker "${COMMON_DOCKER_ARGS[@]}" --gpus "device=${gpu}" --name "${container_name}" "${IMAGE_NAME}" "${PY_BASE_ARGS[@]}" --mode build-db --num-shards "${NUM_SHARDS}" --shard-index "${idx}" --shard-cache-name "${worker_name}")
        if [[ "${REBUILD_CACHE}" == "1" ]]; then
            cmd+=(--rebuild-cache)
        fi
        write_cmd "${cmd_file}" "${cmd[@]}"
        "${cmd[@]}" > "${worker_log}" 2>&1 &
        echo $! > "${worker_pid}"
        echo "[worker] started ${worker_name} gpu=${gpu} pid=$(cat "${worker_pid}") log=${worker_log}"
    done

    local failed=0 pid_file pid worker
    for pid_file in "${PID_DIR}"/db_shard_*.pid; do
        pid="$(cat "${pid_file}")"
        worker="$(basename "${pid_file}" .pid)"
        if ! wait "${pid}"; then
            echo "[error] db worker failed: ${worker}" >&2
            failed=1
        fi
    done
    if [[ "${failed}" != "0" ]]; then
        exit 1
    fi
    echo "[phase] build_db done"
}

merge_db_cache() {
    echo "[phase] merge_db start"
    local container_name cmd_file cmd
    container_name="${CONTAINER_PREFIX}-merge"
    cmd_file="${CMD_DIR}/merge_db.cmd"
    cmd=(docker "${COMMON_DOCKER_ARGS[@]}" --name "${container_name}" "${IMAGE_NAME}" python -m music_attribution.reference.clap --out-dir "${CONTAINER_OUT_DIR}" --db-cache-dir "${CONTAINER_DB_CACHE_DIR}" --mode merge-db)
    write_cmd "${cmd_file}" "${cmd[@]}"
    "${cmd[@]}"
    echo "[phase] merge_db done"
}

run_query() {
    echo "[phase] query_ai start gpu=${QUERY_GPU_DEVICE}"
    local worker_name container_name worker_log worker_pid cmd_file cmd
    worker_name="query_gpu_${QUERY_GPU_DEVICE}"
    container_name="${CONTAINER_PREFIX}-query-g${QUERY_GPU_DEVICE}"
    worker_log="${LOG_DIR}/${worker_name}.log"
    worker_pid="${PID_DIR}/${worker_name}.pid"
    cmd_file="${CMD_DIR}/${worker_name}.cmd"
    cmd=(docker "${COMMON_DOCKER_ARGS[@]}" --gpus "device=${QUERY_GPU_DEVICE}" --name "${container_name}" "${IMAGE_NAME}" "${PY_BASE_ARGS[@]}" --mode query-ai)
    write_cmd "${cmd_file}" "${cmd[@]}"
    "${cmd[@]}" > "${worker_log}" 2>&1 &
    echo $! > "${worker_pid}"
    if ! wait "$(cat "${worker_pid}")"; then
        echo "[error] query worker failed" >&2
        exit 1
    fi
    echo "[phase] query_ai done"
}

if [[ "${REBUILD_CACHE}" == "1" || ! -f "${OUT_DIR_HOST}/db_label_cache/index.csv" ]]; then
    run_db_shards
    merge_db_cache
else
    echo "[phase] reuse_db_cache"
fi

run_query

echo "[phase] done"
EOF_SUPERVISOR

chmod +x "${SUPERVISOR_FILE}"

echo "[launch] image=${IMAGE_NAME}"
echo "[launch] gpu_list=${GPU_LIST}"
echo "[launch] query_gpu=${QUERY_GPU_DEVICE}"
echo "[launch] out_dir=${OUT_DIR_HOST}"
echo "[launch] lastfm_root=${LASTFM_ROOT}"
echo "[launch] docker_memory=${DOCKER_MEMORY_LIMIT}"
echo "[launch] docker_memory_swap=${DOCKER_MEMORY_SWAP}"
echo "[launch] docker_cpus=${DOCKER_CPU_LIMIT}"
echo "[launch] docker_pids=${DOCKER_PIDS_LIMIT}"
echo "[launch] docker_shm=${DOCKER_SHM_SIZE}"
echo "[launch] log=${LOG_FILE}"

RUN_CMD=(bash "${SUPERVISOR_FILE}")
printf '%q ' "${RUN_CMD[@]}" >"${CMD_FILE}"
printf '\n' >>"${CMD_FILE}"

export RUN_ENV
nohup "${RUN_CMD[@]}" >"${LOG_FILE}" 2>&1 &
echo $! >"${PID_FILE}"

echo "[launch] done. monitor with:"
echo "bash scripts/reference/monitor_lastfm_clap_structure_label.sh"
