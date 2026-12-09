#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="${PYTHON_BIN:-${PROJECT_ROOT}/.venv/bin/python}"
MANIFEST="${MANIFEST:-${PROJECT_ROOT}/experiments/robustness_v2/manifests/E02_shared_targets.csv}"
AI_AUDIO_ROOT="${AI_AUDIO_ROOT:-${PROJECT_ROOT}/datasets/AI_gen/audios}"
OUT_ROOT="${OUT_ROOT:-${PROJECT_ROOT}/outputs/robustness_v2/attacks/E03_budgeted_scorer_local}"
ENCODER="${ENCODER:-clap}"
EXPERIMENT_ID="${EXPERIMENT_ID:-E03_budgeted_scorer_local}"
MUQ_MODEL="${MUQ_MODEL:-OpenMuQ/MuQ-large-msd-iter}"
MUQ_REVISION="${MUQ_REVISION:-}"
if [[ "${ENCODER}" == "muq" ]]; then
  TARGET_SR="${TARGET_SR:-48000}"
  REFERENCE_ROOT="${REFERENCE_ROOT:-${PROJECT_ROOT}/outputs/robustness_v2/lastfm_muq_structure_embeddings}"
  PROTO_CACHE="${PROTO_CACHE:-${REFERENCE_ROOT}/mean_prototype}"
  GMM_DIAG_CACHE="${GMM_DIAG_CACHE:-${REFERENCE_ROOT}/gmm_diag}"
  GMM_FULL_CACHE="${GMM_FULL_CACHE:-${REFERENCE_ROOT}/gmm_full}"
else
  TARGET_SR="${TARGET_SR:-48000}"
  REFERENCE_ROOT="${REFERENCE_ROOT:-${PROJECT_ROOT}/datasets/last_fm}"
  PROTO_CACHE="${PROTO_CACHE:-${REFERENCE_ROOT}/mean_prototype}"
  GMM_DIAG_CACHE="${GMM_DIAG_CACHE:-${REFERENCE_ROOT}/gmm_diag_prototype}"
  GMM_FULL_CACHE="${GMM_FULL_CACHE:-${REFERENCE_ROOT}/gmm_full_prototype}"
fi
SCORER="${SCORER:?set SCORER to proto, gmm_diag, or gmm_full}"
TARGET_CLASS="${TARGET_CLASS:-near}"
BUDGET_DB="${BUDGET_DB:?set BUDGET_DB to 6 or 12}"
DEVICE="${DEVICE:-cuda}"
LAMBDA_KERNEL="${LAMBDA_KERNEL:-0}"
LAMBDA_ALIGN="${LAMBDA_ALIGN:-0}"
LAMBDA_FB="${LAMBDA_FB:-0}"
MAX_INSTANCES="${MAX_INSTANCES:-0}"
START_INDEX="${START_INDEX:-0}"
RESUME="${RESUME:-1}"

case "${SCORER}" in
  proto) REFERENCE_CACHE="${PROTO_CACHE}" ;;
  gmm_diag) REFERENCE_CACHE="${GMM_DIAG_CACHE}" ;;
  gmm_full) REFERENCE_CACHE="${GMM_FULL_CACHE}" ;;
  *) echo "[error] invalid SCORER=${SCORER}" >&2; exit 2 ;;
esac
[[ -x "${PYTHON_BIN}" ]] || { echo "[error] Python not found: ${PYTHON_BIN}" >&2; exit 1; }
[[ -f "${MANIFEST}" ]] || { echo "[error] manifest not found: ${MANIFEST}" >&2; exit 1; }

RESUME_ARG="--resume"
[[ "${RESUME}" == "1" ]] || RESUME_ARG="--no-resume"
COMMAND=(
  "${PYTHON_BIN}" -m music_attribution.attacks.budgeted
  --encoder "${ENCODER}"
  --experiment-id "${EXPERIMENT_ID}"
  --manifest "${MANIFEST}"
  --target-class "${TARGET_CLASS}"
  --scorer "${SCORER}"
  --reference-cache "${REFERENCE_CACHE}"
  --audio-root "${AI_AUDIO_ROOT}"
  --out-root "${OUT_ROOT}"
  --budget-db "${BUDGET_DB}"
  --device "${DEVICE}"
  --target-sr "${TARGET_SR}"
  --lambda-kernel "${LAMBDA_KERNEL}"
  --lambda-align "${LAMBDA_ALIGN}"
  --lambda-fb "${LAMBDA_FB}"
  --max-instances "${MAX_INSTANCES}"
  --start-index "${START_INDEX}"
  "${RESUME_ARG}"
)
if [[ "${ENCODER}" == "muq" ]]; then
  COMMAND+=(--muq-model "${MUQ_MODEL}")
  if [[ -n "${MUQ_REVISION}" ]]; then
    COMMAND+=(--muq-revision "${MUQ_REVISION}")
  fi
else
  COMMAND+=(--unsafe-weights)
fi
if [[ -n "${E03_EXTRA_ARGS:-}" ]]; then
  read -r -a EXTRA_ARGS <<< "${E03_EXTRA_ARGS}"
  COMMAND+=("${EXTRA_ARGS[@]}")
fi
exec "${COMMAND[@]}"
