#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

TOP_K="${TOP_K:-500}"
POSTERIOR_TEMPERATURE="${POSTERIOR_TEMPERATURE:-10.0}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-clap}"
RUN_NAME="${RUN_NAME:-score_clean}"

require_file "${QUERY_CACHE}/embeddings.npy"
require_file "${QUERY_CACHE}/segments.csv"
require_file "${QUERY_CACHE}/metadata.json"
require_file "${PROTO_CACHE}/index.csv"
require_file "${GMM_DIAG_CACHE}/index.csv"
require_file "${GMM_DIAG_CACHE}/pca.npz"
require_file "${GMM_FULL_CACHE}/index.csv"
require_file "${GMM_FULL_CACHE}/pca.npz"
prepare_runtime_directories
mkdir -p "${CLEAN_OUTPUT_ROOT}"

runtime_python_command cpu
RUN_FILE="$(mktemp "${CLEAN_OUTPUT_ROOT}/.score_clean.XXXXXX.sh")"
cat >"${RUN_FILE}" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
EOF

PROTO_COMMAND=(
  "${PYTHON_COMMAND[@]}"
  -m music_attribution.cli score-query
  --scorer proto
  --top-k "${TOP_K}"
)
if [[ "${RUNTIME}" == "docker" ]]; then
  PROTO_COMMAND+=(
    --query-cache "$(container_path "${QUERY_CACHE}")"
    --reference-cache "$(container_path "${PROTO_CACHE}")"
    --output-dir "$(container_path "${CLEAN_OUTPUT_ROOT}/${OUTPUT_PREFIX}_proto")"
  )
else
  PROTO_COMMAND+=(
    --query-cache "${QUERY_CACHE}"
    --reference-cache "${PROTO_CACHE}"
    --output-dir "${CLEAN_OUTPUT_ROOT}/${OUTPUT_PREFIX}_proto"
  )
fi
write_command "${RUN_FILE}" "${PROTO_COMMAND[@]}"

GMM_DIAG_COMMAND=(
  "${PYTHON_COMMAND[@]}"
  -m music_attribution.cli score-query
  --scorer gmm
  --top-k "${TOP_K}"
  --posterior-temperature "${POSTERIOR_TEMPERATURE}"
)
if [[ "${RUNTIME}" == "docker" ]]; then
  GMM_DIAG_COMMAND+=(
    --query-cache "$(container_path "${QUERY_CACHE}")"
    --reference-cache "$(container_path "${GMM_DIAG_CACHE}")"
    --output-dir "$(container_path "${CLEAN_OUTPUT_ROOT}/${OUTPUT_PREFIX}_gmm_diag")"
  )
else
  GMM_DIAG_COMMAND+=(
    --query-cache "${QUERY_CACHE}"
    --reference-cache "${GMM_DIAG_CACHE}"
    --output-dir "${CLEAN_OUTPUT_ROOT}/${OUTPUT_PREFIX}_gmm_diag"
  )
fi
write_command "${RUN_FILE}" "${GMM_DIAG_COMMAND[@]}"

GMM_FULL_COMMAND=(
  "${PYTHON_COMMAND[@]}"
  -m music_attribution.cli score-query
  --scorer gmm
  --top-k "${TOP_K}"
  --posterior-temperature "${POSTERIOR_TEMPERATURE}"
)
if [[ "${RUNTIME}" == "docker" ]]; then
  GMM_FULL_COMMAND+=(
    --query-cache "$(container_path "${QUERY_CACHE}")"
    --reference-cache "$(container_path "${GMM_FULL_CACHE}")"
    --output-dir "$(container_path "${CLEAN_OUTPUT_ROOT}/${OUTPUT_PREFIX}_gmm_full")"
  )
else
  GMM_FULL_COMMAND+=(
    --query-cache "${QUERY_CACHE}"
    --reference-cache "${GMM_FULL_CACHE}"
    --output-dir "${CLEAN_OUTPUT_ROOT}/${OUTPUT_PREFIX}_gmm_full"
  )
fi
write_command "${RUN_FILE}" "${GMM_FULL_COMMAND[@]}"
write_command "${RUN_FILE}" rm -f "${CLEAN_OUTPUT_ROOT}/.${RUN_NAME}_run/run.pid"

echo "[config] query_cache=${QUERY_CACHE}"
echo "[config] prototype=${PROTO_CACHE}"
echo "[config] gmm_diag=${GMM_DIAG_CACHE}"
echo "[config] gmm_full=${GMM_FULL_CACHE}"
echo "[config] output=${CLEAN_OUTPUT_ROOT}"
echo "[config] output_prefix=${OUTPUT_PREFIX}"
echo "[config] top_k=${TOP_K}"

launch_script "${RUN_NAME}" "${RUN_FILE}" "${CLEAN_OUTPUT_ROOT}"
rm -f "${RUN_FILE}"
