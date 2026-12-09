#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
REFERENCE_ROOT="${REFERENCE_ROOT:-${PROJECT_ROOT}/outputs/robustness_v2/lastfm_muq_structure_embeddings}"
CLAP_SEGMENTS="${CLAP_SEGMENTS:-${PROJECT_ROOT}/datasets/AI_gen/embeddings/segments.csv}"
VALIDATION_PYTHON="${VALIDATION_PYTHON:-python3}"
SKIP_QUERY_VALIDATION="${SKIP_QUERY_VALIDATION:-0}"

export QUERY_CACHE="${QUERY_CACHE:-${PROJECT_ROOT}/outputs/robustness_v2/embeddings/muq_ai_gen}"
export PROTO_CACHE="${PROTO_CACHE:-${REFERENCE_ROOT}/mean_prototype}"
export GMM_DIAG_CACHE="${GMM_DIAG_CACHE:-${REFERENCE_ROOT}/gmm_diag}"
export GMM_FULL_CACHE="${GMM_FULL_CACHE:-${REFERENCE_ROOT}/gmm_full}"
export CLEAN_OUTPUT_ROOT="${CLEAN_OUTPUT_ROOT:-${PROJECT_ROOT}/outputs/robustness_v2/clean}"
export OUTPUT_PREFIX=muq
export RUN_NAME="${RUN_NAME:-score_muq_clean}"

if [[ "${SKIP_QUERY_VALIDATION}" != "1" ]]; then
  "${VALIDATION_PYTHON}" -m music_attribution.data.validate_query \
    --cache "${QUERY_CACHE}" \
    --clap-segments "${CLAP_SEGMENTS}"
fi

exec bash "${SCRIPT_DIR}/02_score_clean.sh"
