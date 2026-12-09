#!/usr/bin/env bash
set -euo pipefail

# Fit both diagonal- and full-covariance GMM reference models from the same
# Last.fm MuQ embedding cache.  This stage is CPU-only: GPU_DEVICE is neither
# needed nor accepted because no MuQ inference happens here.
#
# Usage:
#   bash scripts/reference/launch_muq_gmms.sh
#
# Override resources if desired:
#   DOCKER_CPU_LIMIT=8 FIT_N_JOBS=8 DOCKER_MEMORY_LIMIT=32g \
#     DOCKER_MEMORY_SWAP=32g bash scripts/reference/launch_muq_gmms.sh

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

IMAGE_NAME="${IMAGE_NAME:-jiahang_clap_test:latest}"
CACHE_HOST_DIR="${CACHE_HOST_DIR:-${HOME}/docker-cache/muq-test}"
DB_CACHE_DIR_HOST="${DB_CACHE_DIR_HOST:-${PROJECT_ROOT}/outputs/lastfm_muq_structure_embeddings/db_label_cache}"
GMM_DIAG_DIR_HOST="${GMM_DIAG_DIR_HOST:-${PROJECT_ROOT}/outputs/lastfm_muq_structure_embeddings/gmm_diag}"
GMM_FULL_DIR_HOST="${GMM_FULL_DIR_HOST:-${PROJECT_ROOT}/outputs/lastfm_muq_structure_embeddings/gmm_full}"

# Match the existing CLAP GMM configuration.
MIN_SEGMENTS_PER_ARTIST="${MIN_SEGMENTS_PER_ARTIST:-10}"
PCA_DIM="${PCA_DIM:-64}"
K_CANDIDATES="${K_CANDIDATES:-1,2,3,4}"
REG_COVAR="${REG_COVAR:-1e-4}"
GMM_N_INIT="${GMM_N_INIT:-3}"
GMM_MAX_ITER="${GMM_MAX_ITER:-200}"
SEED="${SEED:-0}"
INCLUDE_LABELS="${INCLUDE_LABELS:-}"
EXCLUDE_LABELS="${EXCLUDE_LABELS:-start,end}"
ALLOW_SHARDS="${ALLOW_SHARDS:-0}"
REBUILD_GMM="${REBUILD_GMM:-0}"

DOCKER_MEMORY_LIMIT="${DOCKER_MEMORY_LIMIT:-32g}"
DOCKER_MEMORY_SWAP="${DOCKER_MEMORY_SWAP:-32g}"
DOCKER_CPU_LIMIT="${DOCKER_CPU_LIMIT:-8}"
DOCKER_PIDS_LIMIT="${DOCKER_PIDS_LIMIT:-512}"
DOCKER_SHM_SIZE="${DOCKER_SHM_SIZE:-2g}"
FIT_N_JOBS="${FIT_N_JOBS:-${DOCKER_CPU_LIMIT}}"

if [[ ! -f "${DB_CACHE_DIR_HOST}/index.csv" && "${ALLOW_SHARDS}" != "1" ]]; then
    echo "[error] merged cache index missing: ${DB_CACHE_DIR_HOST}/index.csv" >&2
    echo "Set ALLOW_SHARDS=1 only if the cache has not already been merged." >&2
    exit 1
fi
if [[ ! -d "${DB_CACHE_DIR_HOST}" ]]; then
    echo "[error] MuQ db cache not found: ${DB_CACHE_DIR_HOST}" >&2
    exit 1
fi

mkdir -p "${GMM_DIAG_DIR_HOST}" "${GMM_FULL_DIR_HOST}" "${CACHE_HOST_DIR}"

container_path() {
    local host_path="$1"
    printf '/workspace/%s' "$(realpath --relative-to="${PROJECT_ROOT}" "${host_path}")"
}

CONTAINER_DB_CACHE_DIR="$(container_path "${DB_CACHE_DIR_HOST}")"
CONTAINER_GMM_DIAG_DIR="$(container_path "${GMM_DIAG_DIR_HOST}")"
CONTAINER_GMM_FULL_DIR="$(container_path "${GMM_FULL_DIR_HOST}")"

STATE_DIR="${PROJECT_ROOT}/outputs/lastfm_muq_structure_embeddings/.muq_gmm_run"
LOG_DIR="${STATE_DIR}/logs"
CMD_DIR="${STATE_DIR}/cmds"
PID_FILE="${STATE_DIR}/run.pid"
LOG_FILE="${LOG_DIR}/supervisor.log"

if [[ -f "${PID_FILE}" ]]; then
    old_pid="$(cat "${PID_FILE}")"
    if kill -0 "${old_pid}" 2>/dev/null; then
        echo "[error] an existing MuQ GMM run is active: pid=${old_pid}" >&2
        exit 1
    fi
fi

rm -rf "${STATE_DIR}"
mkdir -p "${LOG_DIR}" "${CMD_DIR}"

COMMON_DOCKER_ARGS=(
    run --rm
    --memory "${DOCKER_MEMORY_LIMIT}"
    --memory-swap "${DOCKER_MEMORY_SWAP}"
    --cpus "${DOCKER_CPU_LIMIT}"
    --pids-limit "${DOCKER_PIDS_LIMIT}"
    --shm-size "${DOCKER_SHM_SIZE}"
    --user "$(id -u):$(id -g)"
    -e HOME=/tmp/gmm-home
    -e XDG_CACHE_HOME=/cache
    -e HF_HOME=/cache/huggingface
    -e TORCH_HOME=/cache/torch
    -e OMP_NUM_THREADS=1
    -e MKL_NUM_THREADS=1
    -e OPENBLAS_NUM_THREADS=1
    -v "${PROJECT_ROOT}:/workspace"
    -v "${CACHE_HOST_DIR}:/cache"
    -w /workspace
)

build_command() {
    local covariance_type="$1"
    local output_dir="$2"
    local -n result_ref="$3"
    result_ref=(
        docker "${COMMON_DOCKER_ARGS[@]}"
        "${IMAGE_NAME}"
        python -m music_attribution.reference.fit_gmms
        --db-cache-dir "${CONTAINER_DB_CACHE_DIR}"
        --out-dir "${output_dir}"
        --covariance-type "${covariance_type}"
        --min-segments-per-artist "${MIN_SEGMENTS_PER_ARTIST}"
        --pca-dim "${PCA_DIM}"
        --k-candidates "${K_CANDIDATES}"
        --reg-covar "${REG_COVAR}"
        --gmm-n-init "${GMM_N_INIT}"
        --gmm-max-iter "${GMM_MAX_ITER}"
        --seed "${SEED}"
        --n-jobs "${FIT_N_JOBS}"
        --exclude-labels "${EXCLUDE_LABELS}"
    )
    if [[ "${ALLOW_SHARDS}" == "1" ]]; then
        result_ref+=(--allow-shards)
    fi
    if [[ -n "${INCLUDE_LABELS}" ]]; then
        result_ref+=(--include-labels "${INCLUDE_LABELS}")
    fi
}

write_cmd() {
    local file="$1"; shift
    printf '%q ' "$@" >"${file}"
    printf '\n' >>"${file}"
}

DIAG_CMD=()
FULL_CMD=()
build_command diag "${CONTAINER_GMM_DIAG_DIR}" DIAG_CMD
build_command full "${CONTAINER_GMM_FULL_DIR}" FULL_CMD
write_cmd "${CMD_DIR}/fit_diag.cmd" "${DIAG_CMD[@]}"
write_cmd "${CMD_DIR}/fit_full.cmd" "${FULL_CMD[@]}"

SUPERVISOR="${STATE_DIR}/supervisor.sh"
cat >"${SUPERVISOR}" <<EOF_SUPERVISOR
#!/usr/bin/env bash
set -euo pipefail

if [[ "${REBUILD_GMM}" != "1" && -f "${GMM_DIAG_DIR_HOST}/index.csv" ]]; then
    echo "[phase] reuse gmm_diag: ${GMM_DIAG_DIR_HOST}"
else
    echo "[phase] fit gmm_diag start"
    bash "${CMD_DIR}/fit_diag.cmd" >"${LOG_DIR}/fit_diag.log" 2>&1
    echo "[phase] fit gmm_diag done"
fi

if [[ "${REBUILD_GMM}" != "1" && -f "${GMM_FULL_DIR_HOST}/index.csv" ]]; then
    echo "[phase] reuse gmm_full: ${GMM_FULL_DIR_HOST}"
else
    echo "[phase] fit gmm_full start"
    bash "${CMD_DIR}/fit_full.cmd" >"${LOG_DIR}/fit_full.log" 2>&1
    echo "[phase] fit gmm_full done"
fi

echo "[done] MuQ diag and full GMM caches are ready"
EOF_SUPERVISOR

chmod +x "${SUPERVISOR}"
nohup bash "${SUPERVISOR}" >"${LOG_FILE}" 2>&1 &
echo $! >"${PID_FILE}"

echo "[launch] db_cache=${DB_CACHE_DIR_HOST}"
echo "[launch] diag_output=${GMM_DIAG_DIR_HOST}"
echo "[launch] full_output=${GMM_FULL_DIR_HOST}"
echo "[launch] parameters: min_segments=${MIN_SEGMENTS_PER_ARTIST} pca_dim=${PCA_DIM}"
echo "[launch] k_candidates=${K_CANDIDATES} reg_covar=${REG_COVAR} n_init=${GMM_N_INIT} max_iter=${GMM_MAX_ITER} seed=${SEED}"
echo "[launch] CPU-only: cpus=${DOCKER_CPU_LIMIT} n_jobs=${FIT_N_JOBS} memory=${DOCKER_MEMORY_LIMIT}"
echo "[launch] log=${LOG_FILE}"
echo "[launch] follow with: tail -f '${LOG_FILE}'"
