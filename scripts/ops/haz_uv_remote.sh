#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PROJECT_NAME=bpx-vop-nav
SCRATCH_ROOT="${HAZ_BPX_VOP_SCRATCH:-/scratch/user-runtime/haz/bpx-vop-nav}"
if [[ -n "${HAZ_BPX_VOP_RUNTIME_ROOT:-}" ]]; then
    RUNTIME_ROOT="$HAZ_BPX_VOP_RUNTIME_ROOT"
elif [[ -r "$SCRATCH_ROOT/.runtime-root" ]]; then
    RUNTIME_ROOT="$(<"$SCRATCH_ROOT/.runtime-root")"
else
    RUNTIME_ROOT="$SCRATCH_ROOT"
fi
ENV_ROOT="$RUNTIME_ROOT/.venv"
WHEELHOUSE_ROOT="${HAZ_BPX_VOP_WHEELHOUSE:-/dev/shm/bpx-vop-nav/wheelhouse}"
UV_BIN="$PROJECT_ROOT/.tools/uv/uv"
ISAACLAB_ROOT="$SCRATCH_ROOT/IsaacLab"
ISAACLAB_COMMIT=e0fe79ddbb9f0b5dfae0981e70f99a5e7a40cd79
TASK_RUNNER="$PROJECT_ROOT/scripts/ops/container_task.py"

export PROJECT_ROOT
export BPX_DATA_ROOT="$PROJECT_ROOT/data/datasets"
export BPX_ASSET_ROOT="$PROJECT_ROOT/BPX"
export BPX_CACHE_ROOT="$SCRATCH_ROOT/cache"
export UV_CACHE_DIR="$RUNTIME_ROOT/cache/uv"
export UV_PYTHON_INSTALL_DIR="$SCRATCH_ROOT/python"
export UV_PROJECT_ENVIRONMENT="$ENV_ROOT"
export UV_HTTP_TIMEOUT=120
export UV_HTTP_RETRIES=5
export UV_FIND_LINKS="$WHEELHOUSE_ROOT"
# Isaac Sim's pip archive can preload its bundled NumPy during streamed playback.
# Keep the project environment's OpenBLAS libraries visible to that extension.
NUMPY_LIB_ROOT="$ENV_ROOT/lib/python3.11/site-packages/numpy.libs"
if [[ -d "$NUMPY_LIB_ROOT" ]]; then
    export LD_LIBRARY_PATH="$NUMPY_LIB_ROOT${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export ACCEPT_EULA=Y
export OMNI_KIT_ACCEPT_EULA=YES
export PRIVACY_CONSENT=Y
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export RUN_MODE=remote
export REMOTE_STREAM_IP=127.0.0.1
export LIVESTREAM_PORT=49100

usage() {
    echo 'Usage: haz_uv_remote.sh {init|verify-sync|install|verify|smoke|status|log KIND|shell|train|resume CHECKPOINT|collect|train-vop|compare|play|evaluate|stop KIND|export-stream artifacts|datasets}'
}

require_uv() {
    [[ -x "$UV_BIN" ]] || { echo "uv executable is missing: $UV_BIN (run haz.sh sync)" >&2; exit 1; }
}

require_env() {
    [[ -x "$ENV_ROOT/bin/python" ]] || { echo 'Project uv environment is missing; run haz.sh install' >&2; exit 1; }
    export VIRTUAL_ENV="$ENV_ROOT"
    export PATH="$ENV_ROOT/bin:$PROJECT_ROOT/.tools/uv:$PROJECT_ROOT/.tools:$PATH"
}

task() {
    require_env
    "$ENV_ROOT/bin/python" "$TASK_RUNNER" "$@"
}

case "${1:-help}" in
    init)
        require_uv
        project_marker="$PROJECT_ROOT/.bpx-vop-nav-project"
        scratch_marker="$SCRATCH_ROOT/.bpx-vop-nav-project"
        runtime_marker="$RUNTIME_ROOT/.bpx-vop-nav-project"
        if [[ -e "$project_marker" && "$(<"$project_marker")" != "$PROJECT_NAME" ]]; then
            echo "Unexpected project marker: $project_marker" >&2
            exit 1
        fi
        if [[ -d "$SCRATCH_ROOT" && ! -e "$scratch_marker" && -n "$(find "$SCRATCH_ROOT" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
            echo "Refusing to use non-empty unmarked scratch directory: $SCRATCH_ROOT" >&2
            exit 1
        fi
        if [[ -d "$RUNTIME_ROOT" && ! -e "$runtime_marker" && -n "$(find "$RUNTIME_ROOT" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
            echo "Refusing to use non-empty unmarked runtime directory: $RUNTIME_ROOT" >&2
            exit 1
        fi
        if [[ -e "$runtime_marker" && "$(<"$runtime_marker")" != "$PROJECT_NAME" ]]; then
            echo "Unexpected runtime marker: $runtime_marker" >&2
            exit 1
        fi
        mkdir -p "$PROJECT_ROOT" "$SCRATCH_ROOT" "$RUNTIME_ROOT" "$PROJECT_ROOT/.ops" "$PROJECT_ROOT/logs" "$PROJECT_ROOT/data/datasets" "$SCRATCH_ROOT/cache" "$SCRATCH_ROOT/python" "$ISAACLAB_ROOT"
        printf '%s\n' "$PROJECT_NAME" > "$project_marker"
        printf '%s\n' "$PROJECT_NAME" > "$scratch_marker"
        printf '%s\n' "$PROJECT_NAME" > "$runtime_marker"
        printf '%s\n' "$RUNTIME_ROOT" > "$SCRATCH_ROOT/.runtime-root"
        printf 'Project: %s\nScratch: %s\nRuntime: %s\n' "$PROJECT_ROOT" "$SCRATCH_ROOT" "$RUNTIME_ROOT"
        ;;
    verify-sync)
        require_uv
        [[ -f "$PROJECT_ROOT/BPX/usd/bpx.usd" ]] || { echo 'BPX USD asset is missing' >&2; exit 1; }
        [[ -x "$ISAACLAB_ROOT/isaaclab.sh" ]] || { echo 'Pinned Isaac Lab source is missing' >&2; exit 1; }
        printf '%s\n' "$ISAACLAB_COMMIT" > "$ISAACLAB_ROOT/.bpx-upstream-revision"
        "$UV_BIN" --version
        printf 'BPX direct joint control; Isaac Lab revision: %s\n' "$ISAACLAB_COMMIT"
        ;;
    install)
        require_uv
        "$0" init
        "$0" verify-sync
        mkdir -p "$SCRATCH_ROOT/cache" "$SCRATCH_ROOT/python" "$RUNTIME_ROOT/cache" "$UV_CACHE_DIR"
        "$UV_BIN" python install 3.11 --no-bin
        if [[ ! -x "$ENV_ROOT/bin/python" ]]; then
            "$UV_BIN" venv --python 3.11 "$ENV_ROOT"
        fi
        export VIRTUAL_ENV="$ENV_ROOT"
        export PATH="$ENV_ROOT/bin:$PROJECT_ROOT/.tools/uv:$PROJECT_ROOT/.tools:$PATH"
        shopt -s nullglob
        local_wheels=("$WHEELHOUSE_ROOT"/*.whl)
        if ((${#local_wheels[@]})); then
            requirements_file="$RUNTIME_ROOT/uv-requirements.txt"
            "$UV_BIN" export --project "$PROJECT_ROOT" --locked --format requirements.txt \
                --no-hashes --no-emit-project --output-file "$requirements_file"
            echo "Installing locked dependencies offline with ${#local_wheels[@]} pre-fetched wheels"
            UV_OFFLINE=1 "$UV_BIN" pip sync --python "$ENV_ROOT/bin/python" \
                --find-links "$WHEELHOUSE_ROOT" \
                --index-url https://pypi.org/simple \
                --extra-index-url https://pypi.nvidia.com \
                --extra-index-url https://download.pytorch.org/whl/cu128 \
                "$requirements_file"
        else
            "$UV_BIN" sync --python "$ENV_ROOT/bin/python" --no-install-project
        fi
        # flatdict 4.0.1 imports pkg_resources while building; setuptools 82+ removed it.
        "$UV_BIN" pip install --python "$ENV_ROOT/bin/python" setuptools==80.9.0
        "$UV_BIN" pip install --python "$ENV_ROOT/bin/python" --no-build-isolation flatdict==4.0.1
        "$UV_BIN" pip install --python "$ENV_ROOT/bin/python" setuptools==84.2.1
        TERM=xterm-256color "$ISAACLAB_ROOT/isaaclab.sh" --install none
        "$UV_BIN" pip install --python "$ENV_ROOT/bin/python" --no-deps \
            -e "$PROJECT_ROOT/source/assets" \
            -e "$PROJECT_ROOT/source/envs" \
            -e "$PROJECT_ROOT/source/loco_rl" \
            -e "$PROJECT_ROOT/source/stage2"
        "$0" verify
        ;;
    verify)
        require_env
        "$ENV_ROOT/bin/python" -c 'import torch, isaacsim, isaaclab, gymnasium, numpy, yaml; assert torch.cuda.is_available() and torch.cuda.device_count() > 0, "CUDA GPU unavailable"; print("python imports OK"); print("torch", torch.__version__, "cuda", torch.version.cuda, "gpus", torch.cuda.device_count()); print("isaacsim", isaacsim.__file__); print("isaaclab", isaaclab.__file__)'
        nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader
        ;;
    smoke)
        task smoke
        ;;
    status)
        nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader
        if [[ -x "$ENV_ROOT/bin/python" ]]; then
            "$0" verify
            task status
        else
            echo "Environment: not installed ($ENV_ROOT)"
        fi
        ;;
    log)
        shift
        require_env
        task log "$@"
        ;;
    shell)
        require_env
        exec bash -i
        ;;
    train|collect|train-vop|compare|play|evaluate)
        kind="$1"
        [[ "$kind" != train-vop ]] || kind=train_vop
        shift
        task launch "$kind" "$@"
        ;;
    resume)
        shift
        [[ $# -ge 1 ]] || { echo 'Usage: haz.sh resume CHECKPOINT [train options]' >&2; exit 2; }
        checkpoint="$1"
        shift
        task launch train --checkpoint "$checkpoint" "$@"
        ;;
    stop)
        shift
        task stop "$@"
        ;;
    export-stream)
        shift
        case "${1:-}" in
            artifacts) source_path="$PROJECT_ROOT/logs" ;;
            datasets) source_path="$PROJECT_ROOT/data/datasets" ;;
            *) echo 'Usage: haz.sh export artifacts|datasets DESTINATION' >&2; exit 2 ;;
        esac
        tar -C "$source_path" -czf - .
        ;;
    help|-h|--help)
        usage
        ;;
    *)
        echo "Unknown command: $1" >&2
        usage >&2
        exit 2
        ;;
esac
