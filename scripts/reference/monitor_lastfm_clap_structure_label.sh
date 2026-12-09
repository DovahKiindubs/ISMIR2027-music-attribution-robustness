#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

OUT_DIR_HOST="${OUT_DIR_HOST:-${PROJECT_ROOT}/outputs/ai_gen_vs_lastfm_clap_structure_label}"
STATE_DIR="${OUT_DIR_HOST}/.clap_lastfm_run"
RUN_ENV="${STATE_DIR}/run.env"
CMD_FILE="${STATE_DIR}/run.cmd"
INTERVAL="${INTERVAL:-10}"

if [[ ! -f "${RUN_ENV}" ]]; then
    echo "[error] run state not found: ${RUN_ENV}" >&2
    echo "Start the job first with: bash scripts/reference/launch_lastfm_clap_structure_label.sh" >&2
    exit 1
fi

source "${RUN_ENV}"

elapsed_human() {
    local sec="$1"
    printf '%02d:%02d:%02d' "$((sec/3600))" "$(((sec%3600)/60))" "$((sec%60))"
}

last_match() {
    local pattern="$1"
    local log_file="$2"
    tac "${log_file}" 2>/dev/null | grep -m 1 -E "${pattern}" || true
}

aggregate_db_progress() {
    local done_json=0
    local total_json=0
    local processed_tracks=0
    local total_segments=0
    local shards_done=0
    local shards_total=0
    local log info_line progress_line done_line shard_total_json shard_done_json shard_tracks shard_segments

    for log in "${LOG_DIR}"/db_shard_*.log; do
        shards_total=$((shards_total + 1))
        info_line="$(last_match '^\[info\] building artist label cache from [0-9]+ structure json files.*$' "${log}")"
        progress_line="$(last_match '^\[progress\] db json [0-9]+/[0-9]+ processed_tracks=[0-9]+ segments=[0-9]+$' "${log}")"
        done_line="$(last_match '^\[done\] db cache built labels=.*tracks=[0-9]+ segments=[0-9]+.*$' "${log}")"
        shard_total_json=0
        shard_done_json=0
        shard_tracks=0
        shard_segments=0

        if [[ "${info_line}" =~ from[[:space:]]+([0-9]+)[[:space:]]+structure[[:space:]]+json[[:space:]]+files ]]; then
            shard_total_json="${BASH_REMATCH[1]}"
        fi
        if [[ -n "${progress_line}" && "${progress_line}" =~ db[[:space:]]json[[:space:]]+([0-9]+)/([0-9]+)[[:space:]]processed_tracks=([0-9]+)[[:space:]]segments=([0-9]+) ]]; then
            shard_done_json="${BASH_REMATCH[1]}"
            if [[ "${shard_total_json}" == "0" ]]; then
                shard_total_json="${BASH_REMATCH[2]}"
            fi
            shard_tracks="${BASH_REMATCH[3]}"
            shard_segments="${BASH_REMATCH[4]}"
        fi
        if [[ -n "${done_line}" ]]; then
            if [[ "${shard_total_json}" != "0" ]]; then
                shard_done_json="${shard_total_json}"
            fi
            if [[ "${done_line}" =~ tracks=([0-9]+)[[:space:]]+segments=([0-9]+) ]]; then
                shard_tracks="${BASH_REMATCH[1]}"
                shard_segments="${BASH_REMATCH[2]}"
            fi
            shards_done=$((shards_done + 1))
        fi

        done_json=$((done_json + shard_done_json))
        total_json=$((total_json + shard_total_json))
        processed_tracks=$((processed_tracks + shard_tracks))
        total_segments=$((total_segments + shard_segments))
    done

    printf '%s|%s|%s|%s|%s|%s\n' "${done_json}" "${total_json}" "${processed_tracks}" "${total_segments}" "${shards_done}" "${shards_total}"
}

while true; do
    now="$(date +%s)"
    elapsed="$((now - START_TS))"

    wrapper_status="stopped"
    pid=""
    if [[ -f "${STATE_DIR}/run.pid" ]]; then
        pid="$(cat "${STATE_DIR}/run.pid")"
        if kill -0 "${pid}" 2>/dev/null; then
            wrapper_status="running"
        fi
    fi

    phase_line="$(last_match '^\[phase\] .*$' "${LOG_FILE}")"
    stage="starting"
    if [[ -n "${phase_line}" ]]; then
        stage="${phase_line#\[phase\] }"
    fi

    IFS='|' read -r db_done_json db_total_json db_tracks db_segments db_shards_done db_shards_total <<< "$(aggregate_db_progress)"

    query_log="${LOG_DIR}/query_gpu_${QUERY_GPU_DEVICE}.log"
    ai_total="$(last_match '^\[info\] AI structure json files: .*' "${query_log}")"
    ai_progress="$(last_match '^\[progress\] AI json [0-9]+/[0-9]+ processed_tracks=[0-9]+ segments=[0-9]+$' "${query_log}")"
    final_done="$(last_match '^\[done\] processed_tracks=[0-9]+, processed_segments=[0-9]+, skipped_tracks=[0-9]+, skipped_segments=[0-9]+$' "${query_log}")"
    last_line="$(tac "${query_log}" 2>/dev/null | sed '/^[[:space:]]*$/d' | head -n 1 || true)"
    if [[ -z "${last_line}" ]]; then
        last_line="$(tac "${LOG_FILE}" 2>/dev/null | sed '/^[[:space:]]*$/d' | head -n 1 || true)"
    fi

    clear
    echo "CLAP Last.fm Monitor"
    echo
    echo "image: ${IMAGE_NAME}"
    echo "gpu_list: ${GPU_LIST}"
    echo "query_gpu: ${QUERY_GPU_DEVICE}"
    echo "docker_memory: ${DOCKER_MEMORY_LIMIT:-'(unset)'}"
    echo "docker_memory_swap: ${DOCKER_MEMORY_SWAP:-'(unset)'}"
    echo "docker_cpus: ${DOCKER_CPU_LIMIT:-'(unset)'}"
    echo "docker_pids: ${DOCKER_PIDS_LIMIT:-'(unset)'}"
    echo "docker_shm: ${DOCKER_SHM_SIZE:-'(unset)'}"
    echo "output: ${OUT_DIR_HOST}"
    echo "lastfm_root: ${LASTFM_ROOT}"
    echo "command: ${CMD_FILE}"
    echo "elapsed: $(elapsed_human "${elapsed}")"
    echo "wrapper: ${wrapper_status}${pid:+ pid=${pid}}"
    echo "stage: ${stage}"
    echo
    echo "db cache:"
    if [[ "${db_shards_total}" == "0" ]]; then
        echo "  progress: (no shard logs yet)"
    else
        echo "  jsons: ${db_done_json}/${db_total_json}"
        echo "  processed_tracks: ${db_tracks}"
        echo "  segments: ${db_segments}"
        echo "  shard_done: ${db_shards_done}/${db_shards_total}"
    fi
    echo
    echo "query:"
    echo "  total: ${ai_total:-'(no info yet)'}"
    echo "  progress: ${ai_progress:-'(no progress yet)'}"
    echo "  done: ${final_done:-'(not done yet)'}"
    echo
    echo "workers:"
    for pid_file in "${PID_DIR}"/*.pid; do
        name="$(basename "${pid_file}" .pid)"
        worker_pid="$(cat "${pid_file}")"
        worker_status="stopped"
        if kill -0 "${worker_pid}" 2>/dev/null; then
            worker_status="running"
        fi
        echo "  ${name}: ${worker_status} pid=${worker_pid}"
    done
    echo
    echo "log:"
    echo "  ${last_line:-'(empty log)'}"
    sleep "${INTERVAL}"
done
