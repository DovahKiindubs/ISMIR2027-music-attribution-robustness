#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

OUTPUT_HOST_DIR="${OUTPUT_HOST_DIR:-${PROJECT_ROOT}/outputs/lastfm_allin1_struct}"
STATE_DIR="${OUTPUT_HOST_DIR}/.allin1_lastfm_run"
RUN_ENV="${STATE_DIR}/run.env"
INTERVAL="${INTERVAL:-10}"

if [[ ! -f "${RUN_ENV}" ]]; then
    echo "[error] run state not found: ${RUN_ENV}" >&2
    echo "Start the job first with: bash scripts/structure/launch_allin1_lastfm_multi_gpu.sh" >&2
    exit 1
fi

source "${RUN_ENV}"

LOG_DIR="${STATE_DIR}/logs"
PID_DIR="${STATE_DIR}/pids"

json_count() {
    find "${OUTPUT_HOST_DIR}" -type f -name '*.json' | wc -l | tr -d ' '
}

last_meaningful_log_line() {
    local log_file="$1"
    local line
    while IFS= read -r line; do
        if [[ -z "${line}" ]]; then
            continue
        fi
        if [[ "${line}" == 100%* ]]; then
            continue
        fi
        printf '%s\n' "${line}"
        return 0
    done < <(tac "${log_file}" 2>/dev/null)
    return 1
}

elapsed_human() {
    local sec="$1"
    printf '%02d:%02d:%02d' "$((sec/3600))" "$(((sec%3600)/60))" "$((sec%60))"
}

while true; do
    now="$(date +%s)"
    elapsed="$((now - START_TS))"
    current_json_count="$(json_count)"
    done_count="$((current_json_count - INITIAL_JSON_COUNT))"
    if [[ "${done_count}" -lt 0 ]]; then
        done_count=0
    fi

    total="${TOTAL_FILES}"
    if [[ "${MAX_FILES}" != "0" && "${MAX_FILES}" -lt "${total}" ]]; then
        total="${MAX_FILES}"
    fi
    if [[ "${INITIAL_JSON_COUNT}" -gt "${total}" ]]; then
        total=0
    else
        total="$((total - INITIAL_JSON_COUNT))"
    fi

    if [[ "${done_count}" -gt "${total}" ]]; then
        done_count="${total}"
    fi

    remaining="$((total - done_count))"
    rate_per_hour=0
    eta_sec=0
    if [[ "${elapsed}" -gt 0 ]]; then
        rate_per_hour=$(( done_count * 3600 / elapsed ))
    fi
    if [[ "${done_count}" -gt 0 ]]; then
        eta_sec=$(( remaining * elapsed / done_count ))
    fi

    clear
    echo "allin1 Last.fm Monitor"
    echo
    echo "output: ${OUTPUT_HOST_DIR}"
    echo "dataset: ${DATASET_HOST_DIR}"
    echo "gpus: ${GPU_LIST}"
    echo "elapsed: $(elapsed_human "${elapsed}")"
    echo "existing_before_launch: ${INITIAL_JSON_COUNT}"
    echo "done_this_run: ${done_count}/${total}"
    if [[ "${total}" -gt 0 ]]; then
        printf 'progress: %.2f%%\n' "$(awk "BEGIN {print (${done_count} / ${total}) * 100}")"
    else
        echo "progress: 100.00%"
    fi
    echo "rate: ${rate_per_hour} files/hour"
    echo "eta: $(elapsed_human "${eta_sec}")"
    echo
    echo "workers:"
    for pid_file in "${PID_DIR}"/*.pid; do
        [[ -e "${pid_file}" ]] || continue
        pid="$(cat "${pid_file}")"
        name="$(basename "${pid_file}" .pid)"
        if kill -0 "${pid}" 2>/dev/null; then
            status="running"
        else
            status="stopped"
        fi
        echo "  ${name}: ${status} pid=${pid}"
    done
    echo
    echo "recent logs:"
    for log_file in "${LOG_DIR}"/*.log; do
        [[ -e "${log_file}" ]] || continue
        name="$(basename "${log_file}")"
        last_line="$(last_meaningful_log_line "${log_file}" || true)"
        if [[ -z "${last_line}" ]]; then
            last_line="(no meaningful log line yet)"
        fi
        echo "  ${name}: ${last_line}"
    done
    sleep "${INTERVAL}"
done
