#!/usr/bin/env bash
set -euo pipefail

# Run the frozen E03/E06 matrix:
#   3 scorers x near targets x 2 magnitude budgets = 6 combinations.
#
# The runner is intentionally invoked serially. Each invocation loads one
# encoder model and one scorer cache, which is usually the safest choice on a single
# Merlin GPU.  Existing per-segment reports are reused by the runner (RESUME=1).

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
DEVICE="${DEVICE:-cuda}"
RESUME="${RESUME:-1}"
DRY_RUN="${DRY_RUN:-0}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
STEPS="${STEPS:-1500}"
RESTARTS="${RESTARTS:-4}"
LR="${LR:-3e-3}"
LAMBDA_KERNEL="${LAMBDA_KERNEL:-0}"
LAMBDA_ALIGN="${LAMBDA_ALIGN:-0}"
LAMBDA_FB="${LAMBDA_FB:-0}"
BUDGET_FFT="${BUDGET_FFT:-512}"
BUDGET_PROJECTION_ITERS="${BUDGET_PROJECTION_ITERS:-14}"
MAX_INSTANCES="${MAX_INSTANCES:-0}"
START_INDEX="${START_INDEX:-0}"

# Space-separated lists are overridable for a deliberately smaller rerun, while
# the defaults below are the frozen E03 matrix.
SCORERS=( ${SCORERS:-proto gmm_diag gmm_full} )
TARGET_CLASSES=( ${TARGET_CLASSES:-near} )
BUDGETS_DB=( ${BUDGETS_DB:-6 12} )

[[ -x "${PYTHON_BIN}" ]] || { echo "[error] Python not found: ${PYTHON_BIN}" >&2; exit 1; }
[[ -f "${MANIFEST}" ]] || { echo "[error] manifest not found: ${MANIFEST}" >&2; exit 1; }
[[ -d "${AI_AUDIO_ROOT}" ]] || { echo "[error] audio root not found: ${AI_AUDIO_ROOT}" >&2; exit 1; }

if [[ "${RESUME}" == "1" ]]; then
  RESUME_ARG="--resume"
else
  RESUME_ARG="--no-resume"
fi

run_one() {
  local scorer="$1"
  local target_class="$2"
  local budget_db="$3"
  local reference_cache
  case "${scorer}" in
    proto) reference_cache="${PROTO_CACHE}" ;;
    gmm_diag) reference_cache="${GMM_DIAG_CACHE}" ;;
    gmm_full) reference_cache="${GMM_FULL_CACHE}" ;;
    *) echo "[error] invalid scorer=${scorer}" >&2; return 2 ;;
  esac
  [[ -d "${reference_cache}" ]] || { echo "[error] reference cache not found: ${reference_cache}" >&2; return 1; }

  local log_dir="${OUT_ROOT}/.matrix_run/logs"
  local log_file="${log_dir}/${scorer}_${target_class}_${budget_db}db.log"
  mkdir -p "${log_dir}"
  local -a command=(
    "${PYTHON_BIN}" -m music_attribution.attacks.budgeted
    --encoder "${ENCODER}"
    --experiment-id "${EXPERIMENT_ID}"
    --manifest "${MANIFEST}"
    --target-class "${target_class}"
    --scorer "${scorer}"
    --reference-cache "${reference_cache}"
    --audio-root "${AI_AUDIO_ROOT}"
    --out-root "${OUT_ROOT}"
    --budget-db "${budget_db}"
    --device "${DEVICE}"
    --target-sr "${TARGET_SR}"
    --steps "${STEPS}"
    --restarts "${RESTARTS}"
    --lr "${LR}"
    --lambda-kernel "${LAMBDA_KERNEL}"
    --lambda-align "${LAMBDA_ALIGN}"
    --lambda-fb "${LAMBDA_FB}"
    --budget-fft "${BUDGET_FFT}"
    --budget-projection-iters "${BUDGET_PROJECTION_ITERS}"
    --max-instances "${MAX_INSTANCES}"
    --start-index "${START_INDEX}"
    "${RESUME_ARG}"
  )
  if [[ "${ENCODER}" == "muq" ]]; then
    command+=(--muq-model "${MUQ_MODEL}")
    if [[ -n "${MUQ_REVISION}" ]]; then
      command+=(--muq-revision "${MUQ_REVISION}")
    fi
  else
    command+=(--unsafe-weights)
  fi

  echo ""
  echo "============================================================"
  echo "[matrix] scorer=${scorer} target_class=${target_class} budget_db=${budget_db}"
  echo "[matrix] log=${log_file}"
  printf '[matrix] command:'; printf ' %q' "${command[@]}"; echo ""
  if [[ "${DRY_RUN}" == "1" ]]; then
    return 0
  fi

  if "${command[@]}" 2>&1 | tee "${log_file}"; then
    echo "[matrix] completed scorer=${scorer} target_class=${target_class} budget_db=${budget_db}"
    return 0
  fi
  local status="${PIPESTATUS[0]}"
  echo "[matrix] FAILED scorer=${scorer} target_class=${target_class} budget_db=${budget_db} status=${status}" >&2
  return "${status}"
}

total=$(( ${#SCORERS[@]} * ${#TARGET_CLASSES[@]} * ${#BUDGETS_DB[@]} ))
echo "[matrix] combinations=${total} encoder=${ENCODER} device=${DEVICE} resume=${RESUME} dry_run=${DRY_RUN}"
completed=0
failed=0
for scorer in "${SCORERS[@]}"; do
  for target_class in "${TARGET_CLASSES[@]}"; do
    for budget_db in "${BUDGETS_DB[@]}"; do
      if run_one "${scorer}" "${target_class}" "${budget_db}"; then
        completed=$((completed + 1))
      else
        failed=$((failed + 1))
        if [[ "${CONTINUE_ON_ERROR}" != "1" ]]; then
          echo "[matrix] stopping after first failure; set CONTINUE_ON_ERROR=1 to continue" >&2
          exit 1
        fi
      fi
    done
  done
done

echo "[matrix] done total=${total} completed=${completed} failed=${failed}"
if [[ "${failed}" -ne 0 ]]; then
  exit 1
fi
