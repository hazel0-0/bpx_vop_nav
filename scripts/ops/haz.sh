#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REMOTE_HOST=haz
REMOTE_ROOT="${HAZ_BPX_VOP_ROOT:-/home/haz/projects/bpx-vop-nav}"
REMOTE_SCRATCH="${HAZ_BPX_VOP_SCRATCH:-/scratch/user-runtime/haz/bpx-vop-nav}"
ISAACLAB_SOURCE="${BPX_ISAACLAB_SOURCE:-/home/gao/haz/isaacsim/IsaacLab0.54.0}"
ISAACLAB_COMMIT=e0fe79ddbb9f0b5dfae0981e70f99a5e7a40cd79
LOCAL_PYTHON_ROOT="${HAZ_BPX_VOP_LOCAL_PYTHON_ROOT:-/tmp/bpx-vop-nav-python}"

usage() {
    cat <<'EOF'
Usage: haz.sh COMMAND [ARGS]

Setup:       sync | install | verify | smoke
Tasks:       status | log KIND | shell | train | resume CHECKPOINT
             collect | train-vop | compare | play | evaluate | stop KIND
Results:     export artifacts|datasets DESTINATION
EOF
}

remote() {
    local root_q scratch_q runtime_q args_q runtime_assignment
    printf -v root_q '%q' "$REMOTE_ROOT"
    printf -v scratch_q '%q' "$REMOTE_SCRATCH"
    printf -v args_q '%q ' "$@"
    runtime_assignment=
    if [[ -n "${HAZ_BPX_VOP_RUNTIME_ROOT:-}" ]]; then
        printf -v runtime_q '%q' "$HAZ_BPX_VOP_RUNTIME_ROOT"
        runtime_assignment="HAZ_BPX_VOP_RUNTIME_ROOT=$runtime_q "
    fi
    ssh "$REMOTE_HOST" "cd $root_q && HAZ_BPX_VOP_SCRATCH=$scratch_q ${runtime_assignment}./scripts/ops/haz_uv_remote.sh $args_q"
}

case "${1:-help}" in
    sync)
        command -v rsync >/dev/null || { echo 'rsync is required locally' >&2; exit 1; }
        command -v uv >/dev/null || { echo 'uv is required locally to provision the remote executable' >&2; exit 1; }
        [[ -x "$ISAACLAB_SOURCE/isaaclab.sh" ]] || { echo "Isaac Lab source not found: $ISAACLAB_SOURCE" >&2; exit 1; }
        actual_commit="$(git -C "$ISAACLAB_SOURCE" rev-parse HEAD)"
        [[ "$actual_commit" == "$ISAACLAB_COMMIT" ]] || {
            echo "Isaac Lab revision mismatch: $actual_commit != $ISAACLAB_COMMIT" >&2
            exit 1
        }
        local_python="$(UV_PYTHON_INSTALL_DIR="$LOCAL_PYTHON_ROOT" uv python find 3.11)" || {
            echo "Prepare Python 3.11 first: uv python install 3.11 --install-dir $LOCAL_PYTHON_ROOT --no-bin" >&2
            exit 1
        }
        local_python="$(readlink -f "$local_python")"
        local_python_root="$(dirname "$(dirname "$local_python")")"
        local_python_name="$(basename "$local_python_root")"

        printf -v root_q '%q' "$REMOTE_ROOT"
        printf -v scratch_q '%q' "$REMOTE_SCRATCH"
        printf -v project_marker_q '%q' "$REMOTE_ROOT/.bpx-vop-nav-project"
        printf -v scratch_marker_q '%q' "$REMOTE_SCRATCH/.bpx-vop-nav-project"
        ssh "$REMOTE_HOST" "set -e; if [[ -e $root_q ]]; then grep -qx bpx-vop-nav $project_marker_q || { echo 'Remote project path is unmarked or belongs to another project' >&2; exit 1; }; else mkdir -p $root_q; printf '%s\\n' bpx-vop-nav > $project_marker_q; fi; if [[ -e $scratch_q ]]; then grep -qx bpx-vop-nav $scratch_marker_q || { echo 'Remote scratch path is unmarked or belongs to another project' >&2; exit 1; }; else mkdir -p $scratch_q; printf '%s\\n' bpx-vop-nav > $scratch_marker_q; fi; mkdir -p $root_q/.tools/uv $root_q/scripts/ops $scratch_q/python/$local_python_name $scratch_q/IsaacLab"
        rsync -az \
            --exclude='.git/' --exclude='.ops/' --exclude='logs/' \
            --exclude='pretrained/' --exclude='exports/' --exclude='record/' \
            --exclude='.venv/' --exclude='venv/' --exclude='__pycache__/' \
            --exclude='.pytest_cache/' --exclude='.ruff_cache/' \
            --exclude='.tools/' --exclude='.deps/' \
            "$PROJECT_ROOT/" "$REMOTE_HOST:$REMOTE_ROOT/"
        rsync -az "$(command -v uv)" "$REMOTE_HOST:$REMOTE_ROOT/.tools/uv/"
        isaaclab_dest="$REMOTE_SCRATCH/IsaacLab"
        printf -v isaaclab_dest_q '%q' "$isaaclab_dest"
        git -C "$ISAACLAB_SOURCE" archive --format=tar "$ISAACLAB_COMMIT" \
            | ssh "$REMOTE_HOST" "tar -xf - -C $isaaclab_dest_q"
        rsync -az "$local_python_root/" "$REMOTE_HOST:$REMOTE_SCRATCH/python/$local_python_name/"
        remote init
        remote verify-sync
        ;;
    export)
        [[ $# == 3 ]] || { usage >&2; exit 2; }
        scope="$2"
        destination="$3"
        [[ "$scope" == artifacts || "$scope" == datasets ]] || { usage >&2; exit 2; }
        [[ ! -e "$destination" ]] || { echo "Destination must be new: $destination" >&2; exit 1; }
        mkdir -p "$destination"
        set -o pipefail
        remote export-stream "$scope" | tar -xz -C "$destination"
        echo "Exported $scope to $destination"
        ;;
    help|-h|--help)
        usage
        ;;
    *)
        remote "$@"
        ;;
esac
