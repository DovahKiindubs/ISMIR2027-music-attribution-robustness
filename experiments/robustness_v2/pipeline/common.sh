#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

IMAGE_NAME="${IMAGE_NAME:-jiahang_clap_test:latest}"
CACHE_HOST_DIR="${CACHE_HOST_DIR:-${HOME}/docker-cache/clap-test}"
RUNTIME="${RUNTIME:-native}"
PYTHON_BIN="${PYTHON_BIN:-${PROJECT_ROOT}/.venv/bin/python}"
NATIVE_CACHE_DIR="${NATIVE_CACHE_DIR:-${PROJECT_ROOT}/.cache}"

AI_AUDIO_ROOT="${AI_AUDIO_ROOT:-${PROJECT_ROOT}/datasets/AI_gen/audios}"
AI_STRUCTURE_ROOT="${AI_STRUCTURE_ROOT:-${PROJECT_ROOT}/datasets/AI_gen/structure}"
AI_MANIFEST="${AI_MANIFEST:-${PROJECT_ROOT}/datasets/AI_gen/manifest.csv}"
IDENTITY_INDEX="${IDENTITY_INDEX:-${PROJECT_ROOT}/experiments/robustness_v2/manifests/ai_gen_identity.csv}"
QUERY_CACHE="${QUERY_CACHE:-${PROJECT_ROOT}/datasets/AI_gen/embeddings}"

LASTFM_ROOT="${LASTFM_ROOT:-${PROJECT_ROOT}/datasets/last_fm}"
PROTO_CACHE="${PROTO_CACHE:-${LASTFM_ROOT}/mean_prototype}"
GMM_DIAG_CACHE="${GMM_DIAG_CACHE:-${LASTFM_ROOT}/gmm_diag_prototype}"
GMM_FULL_CACHE="${GMM_FULL_CACHE:-${LASTFM_ROOT}/gmm_full_prototype}"
CLEAN_OUTPUT_ROOT="${CLEAN_OUTPUT_ROOT:-${PROJECT_ROOT}/outputs/robustness_v2/clean}"

BACKGROUND="${BACKGROUND:-1}"
DRY_RUN="${DRY_RUN:-0}"
DOCKER_MEMORY_LIMIT="${DOCKER_MEMORY_LIMIT:-12g}"
DOCKER_MEMORY_SWAP="${DOCKER_MEMORY_SWAP:-12g}"
DOCKER_CPU_LIMIT="${DOCKER_CPU_LIMIT:-4}"
DOCKER_PIDS_LIMIT="${DOCKER_PIDS_LIMIT:-256}"
DOCKER_SHM_SIZE="${DOCKER_SHM_SIZE:-1g}"

require_file() {
  if [[ ! -f "$1" ]]; then
    echo "[error] file not found: $1" >&2
    exit 1
  fi
}

require_directory() {
  if [[ ! -d "$1" ]]; then
    echo "[error] directory not found: $1" >&2
    exit 1
  fi
}

prepare_runtime_directories() {
  case "${RUNTIME}" in
    docker) mkdir -p "${CACHE_HOST_DIR}" ;;
    native) mkdir -p "${NATIVE_CACHE_DIR}" ;;
    *)
      echo "[error] RUNTIME must be docker or native, got: ${RUNTIME}" >&2
      exit 2
      ;;
  esac
}

project_relative() {
  python3 -c '
import os
import sys

path = os.path.abspath(sys.argv[1])
root = os.path.abspath(sys.argv[2])
relative = os.path.relpath(path, root)
if relative == ".." or relative.startswith("../"):
    raise SystemExit(f"path must be inside project root: {path}")
print(relative)
' "$1" "${PROJECT_ROOT}"
}

container_path() {
  printf '/workspace/%s' "$(project_relative "$1")"
}

docker_common_args() {
  DOCKER_ARGS=(
    docker run --rm
    --memory "${DOCKER_MEMORY_LIMIT}"
    --memory-swap "${DOCKER_MEMORY_SWAP}"
    --cpus "${DOCKER_CPU_LIMIT}"
    --pids-limit "${DOCKER_PIDS_LIMIT}"
    --shm-size "${DOCKER_SHM_SIZE}"
    --user "$(id -u):$(id -g)"
    -e HOME=/tmp/music-attribution-home
    -e XDG_CACHE_HOME=/cache
    -e HF_HOME=/cache/huggingface
    -e TORCH_HOME=/cache/torch
    -e MPLCONFIGDIR=/tmp/matplotlib
    -e PYTHONPATH=/workspace/src
    -v "${PROJECT_ROOT}:/workspace"
    -v "${CACHE_HOST_DIR}:/cache"
    -w /workspace
  )
}

runtime_python_command() {
  local resource="$1"
  case "${RUNTIME}" in
    docker)
      docker_common_args
      PYTHON_COMMAND=("${DOCKER_ARGS[@]}")
      if [[ "${resource}" == "gpu" ]]; then
        PYTHON_COMMAND+=(--gpus "device=${GPU_DEVICE}")
      fi
      PYTHON_COMMAND+=("${IMAGE_NAME}" python)
      ;;
    native)
      if [[ ! -x "${PYTHON_BIN}" ]]; then
        echo "[error] native Python not found: ${PYTHON_BIN}" >&2
        echo "[error] run experiments/robustness_v2/pipeline/setup_merlin_env.sh first" >&2
        exit 1
      fi
      mkdir -p \
        "${NATIVE_CACHE_DIR}/huggingface" \
        "${NATIVE_CACHE_DIR}/torch" \
        "${NATIVE_CACHE_DIR}/matplotlib"
      PYTHON_COMMAND=(
        env
        "PYTHONPATH=${PROJECT_ROOT}/src"
        "XDG_CACHE_HOME=${NATIVE_CACHE_DIR}"
        "HF_HOME=${NATIVE_CACHE_DIR}/huggingface"
        "TORCH_HOME=${NATIVE_CACHE_DIR}/torch"
        "MPLCONFIGDIR=${NATIVE_CACHE_DIR}/matplotlib"
      )
      if [[ "${resource}" == "gpu" ]]; then
        PYTHON_COMMAND+=("CUDA_VISIBLE_DEVICES=${GPU_DEVICE}")
      fi
      PYTHON_COMMAND+=("${PYTHON_BIN}")
      ;;
    *)
      echo "[error] RUNTIME must be docker or native, got: ${RUNTIME}" >&2
      exit 2
      ;;
  esac
}

write_command() {
  local path="$1"
  shift
  printf '%q ' "$@" >>"${path}"
  printf '\n' >>"${path}"
}

launch_script() {
  local name="$1"
  local run_script="$2"
  local output_root="$3"
  local state_dir="${output_root}/.${name}_run"
  local log_file="${state_dir}/run.log"
  local pid_file="${state_dir}/run.pid"

  if [[ -f "${pid_file}" ]]; then
    local existing_pid
    existing_pid="$(cat "${pid_file}")"
    if kill -0 "${existing_pid}" 2>/dev/null; then
      echo "[error] ${name} already running: pid=${existing_pid}" >&2
      exit 1
    fi
  fi

  mkdir -p "${state_dir}"
  cp "${run_script}" "${state_dir}/run.sh"
  chmod +x "${state_dir}/run.sh"

  echo "[launch] stage=${name}"
  echo "[launch] runtime=${RUNTIME}"
  echo "[launch] script=${state_dir}/run.sh"
  echo "[launch] log=${log_file}"

  if [[ "${DRY_RUN}" == "1" ]]; then
    sed -n '1,240p' "${state_dir}/run.sh"
    return 0
  fi

  if [[ "${BACKGROUND}" == "1" ]]; then
    nohup bash "${state_dir}/run.sh" >"${log_file}" 2>&1 &
    echo $! >"${pid_file}"
    echo "[launch] started pid=$(cat "${pid_file}")"
    echo "[launch] follow: tail -f ${log_file}"
  else
    bash "${state_dir}/run.sh" 2>&1 | tee "${log_file}"
  fi
}
