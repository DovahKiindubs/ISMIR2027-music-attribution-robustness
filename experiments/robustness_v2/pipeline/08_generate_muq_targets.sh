#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
TARGET_OUTPUT_ROOT="${TARGET_OUTPUT_ROOT:-${PROJECT_ROOT}/experiments/robustness_v2/manifests}"

export ENCODER=muq
export CLEAN_OUTPUT_ROOT="${CLEAN_OUTPUT_ROOT:-${PROJECT_ROOT}/outputs/robustness_v2/clean}"
export TARGET_OUTPUT_ROOT
export TARGET_MANIFEST="${TARGET_MANIFEST:-${TARGET_OUTPUT_ROOT}/E06_muq_scorer_local_targets.csv}"
export TARGET_SUMMARY="${TARGET_SUMMARY:-${TARGET_OUTPUT_ROOT}/E06_muq_scorer_local_targets.summary.json}"
export SELECTION_SEED="${SELECTION_SEED:-E06-muq-local-v1}"
export TARGET_CLASSES="${TARGET_CLASSES:-near}"

exec bash "${SCRIPT_DIR}/03_generate_shared_targets.sh"
