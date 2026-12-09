#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

export ENCODER=muq
export EXPERIMENT_ID=E06_muq_replication
export TARGET_SR="${TARGET_SR:-48000}"
export MANIFEST="${MANIFEST:-${PROJECT_ROOT}/experiments/robustness_v2/manifests/E06_muq_scorer_local_targets.csv}"
export REFERENCE_ROOT="${REFERENCE_ROOT:-${PROJECT_ROOT}/outputs/robustness_v2/lastfm_muq_structure_embeddings}"
export OUT_ROOT="${OUT_ROOT:-${PROJECT_ROOT}/outputs/robustness_v2/attacks/E06_muq_replication}"

exec bash "${SCRIPT_DIR}/04_run_e03_budgeted.sh"
