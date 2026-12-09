#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

GPU_DEVICE="${GPU_DEVICE:-0}"
DEVICE="${DEVICE:-cuda}"
ENCODER="${ENCODER:-clap}"
if [[ "${ENCODER}" == "muq" ]]; then
  TARGET_SAMPLE_RATE="${TARGET_SAMPLE_RATE:-48000}"
else
  TARGET_SAMPLE_RATE="${TARGET_SAMPLE_RATE:-48000}"
fi
MUQ_MODEL="${MUQ_MODEL:-OpenMuQ/MuQ-large-msd-iter}"
MUQ_REVISION="${MUQ_REVISION:-}"
RUN_NAME="${RUN_NAME:-extract_query}"
CROP_SEED="${CROP_SEED:-0}"
EXPECTED_TRACKS="${EXPECTED_TRACKS:-100}"
FORCE_IDENTITY="${FORCE_IDENTITY:-0}"
OVERWRITE_QUERY="${OVERWRITE_QUERY:-0}"
UNSAFE_WEIGHTS="${UNSAFE_WEIGHTS:-1}"
MAX_TRACKS="${MAX_TRACKS:-0}"

require_directory "${AI_AUDIO_ROOT}"
require_directory "${AI_STRUCTURE_ROOT}"
require_file "${AI_MANIFEST}"
require_file "${PROJECT_ROOT}/src/music_attribution/data/identity.py"
prepare_runtime_directories
mkdir -p "$(dirname "${IDENTITY_INDEX}")" "${QUERY_CACHE}"

IDENTITY_COMMAND=(
  python3 -m music_attribution.data.identity prepare
  --audio-root "${AI_AUDIO_ROOT}"
  --structure-root "${AI_STRUCTURE_ROOT}"
  --manifest "${AI_MANIFEST}"
  --output "${IDENTITY_INDEX}"
  --expected-tracks "${EXPECTED_TRACKS}"
)
if [[ "${FORCE_IDENTITY}" == "1" ]]; then
  IDENTITY_COMMAND+=(--force)
fi
"${IDENTITY_COMMAND[@]}"

runtime_python_command gpu
RUN_FILE="$(mktemp "${QUERY_CACHE}/.extract_query.XXXXXX.sh")"
cat >"${RUN_FILE}" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
EOF

COMMAND=(
  "${PYTHON_COMMAND[@]}"
  -m music_attribution.cli extract-query
  --encoder "${ENCODER}"
  --device "${DEVICE}"
  --target-sample-rate "${TARGET_SAMPLE_RATE}"
  --crop-seed "${CROP_SEED}"
  --exclude-labels start,end
  --max-tracks "${MAX_TRACKS}"
)
if [[ "${ENCODER}" == "muq" ]]; then
  COMMAND+=(--muq-model "${MUQ_MODEL}")
  if [[ -n "${MUQ_REVISION}" ]]; then
    COMMAND+=(--muq-revision "${MUQ_REVISION}")
  fi
fi
if [[ "${RUNTIME}" == "docker" ]]; then
  COMMAND+=(
    --project-root /workspace
    --audio-root "$(container_path "${AI_AUDIO_ROOT}")"
    --structure-root "$(container_path "${AI_STRUCTURE_ROOT}")"
    --identity-index "$(container_path "${IDENTITY_INDEX}")"
    --query-cache "$(container_path "${QUERY_CACHE}")"
  )
else
  COMMAND+=(
    --project-root "${PROJECT_ROOT}"
    --audio-root "${AI_AUDIO_ROOT}"
    --structure-root "${AI_STRUCTURE_ROOT}"
    --identity-index "${IDENTITY_INDEX}"
    --query-cache "${QUERY_CACHE}"
  )
fi
if [[ "${ENCODER}" == "clap" && "${UNSAFE_WEIGHTS}" == "1" ]]; then
  COMMAND+=(--unsafe-weights)
fi
if [[ "${OVERWRITE_QUERY}" == "1" ]]; then
  COMMAND+=(--overwrite)
fi
write_command "${RUN_FILE}" "${COMMAND[@]}"
write_command "${RUN_FILE}" rm -f "${QUERY_CACHE}/.${RUN_NAME}_run/run.pid"

echo "[config] audio=${AI_AUDIO_ROOT}"
echo "[config] structures=${AI_STRUCTURE_ROOT}"
echo "[config] identity=${IDENTITY_INDEX}"
echo "[config] query_cache=${QUERY_CACHE}"
echo "[config] encoder=${ENCODER} sample_rate=${TARGET_SAMPLE_RATE}"
echo "[config] gpu=${GPU_DEVICE} crop_seed=${CROP_SEED} max_tracks=${MAX_TRACKS}"

launch_script "${RUN_NAME}" "${RUN_FILE}" "${QUERY_CACHE}"
rm -f "${RUN_FILE}"
