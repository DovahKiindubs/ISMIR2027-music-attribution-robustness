#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

export ENCODER=muq
export TARGET_SAMPLE_RATE="${TARGET_SAMPLE_RATE:-48000}"
export QUERY_CACHE="${QUERY_CACHE:-${PROJECT_ROOT}/outputs/robustness_v2/embeddings/muq_ai_gen}"
export CACHE_HOST_DIR="${CACHE_HOST_DIR:-${HOME}/docker-cache/muq-test}"
export RUN_NAME="${RUN_NAME:-extract_muq_query}"

exec bash "${SCRIPT_DIR}/01_extract_query_embeddings.sh"
