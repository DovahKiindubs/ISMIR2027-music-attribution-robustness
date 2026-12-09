#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

CLEAN_OUTPUT_ROOT="${CLEAN_OUTPUT_ROOT:-${PROJECT_ROOT}/outputs/robustness_v2/clean}"
TARGET_OUTPUT_ROOT="${TARGET_OUTPUT_ROOT:-${PROJECT_ROOT}/experiments/robustness_v2/manifests}"
TARGET_MANIFEST="${TARGET_MANIFEST:-${TARGET_OUTPUT_ROOT}/E02_shared_targets.csv}"
TARGET_SUMMARY="${TARGET_SUMMARY:-${TARGET_OUTPUT_ROOT}/E02_shared_targets.summary.json}"
SELECTION_SEED="${SELECTION_SEED:-E02-local-v2}"
ENCODER="${ENCODER:-clap}"
TARGET_CLASSES="${TARGET_CLASSES:-near far}"
PYTHON_BIN="${PYTHON_BIN:-${PROJECT_ROOT}/.venv/bin/python}"

for path in \
  "${CLEAN_OUTPUT_ROOT}/${ENCODER}_proto/segment_predictions.csv" \
  "${CLEAN_OUTPUT_ROOT}/${ENCODER}_proto/segment_rankings.csv" \
  "${CLEAN_OUTPUT_ROOT}/${ENCODER}_gmm_diag/segment_predictions.csv" \
  "${CLEAN_OUTPUT_ROOT}/${ENCODER}_gmm_diag/segment_rankings.csv" \
  "${CLEAN_OUTPUT_ROOT}/${ENCODER}_gmm_full/segment_predictions.csv" \
  "${CLEAN_OUTPUT_ROOT}/${ENCODER}_gmm_full/segment_rankings.csv"; do
  [[ -f "${path}" ]] || { echo "[error] file not found: ${path}" >&2; exit 1; }
done

[[ -x "${PYTHON_BIN}" ]] || { echo "[error] Python not found: ${PYTHON_BIN}" >&2; exit 1; }
mkdir -p "${TARGET_OUTPUT_ROOT}"
read -r -a TARGET_CLASS_LIST <<< "${TARGET_CLASSES}"

exec "${PYTHON_BIN}" -m music_attribution.data.targets \
  --clean-root "${CLEAN_OUTPUT_ROOT}" \
  --output "${TARGET_MANIFEST}" \
  --summary "${TARGET_SUMMARY}" \
  --encoder "${ENCODER}" \
  --target-classes "${TARGET_CLASS_LIST[@]}" \
  --selection-seed "${SELECTION_SEED}"
