#!/usr/bin/env bash
# Run Glassbox jobs on the rented vast.ai RTX 5090 (paid by the hour; owner-approved for week 2b only).
# The instance address lives in docs/context/vast.md; Aside creates and destroys the instance.
#
# Usage:
#   scripts/vast.sh sync [ref]                 ship a local git ref (default HEAD) and check it out remotely
#   scripts/vast.sh setup                      (re)install Python deps on top of the image's CUDA torch
#   scripts/vast.sh run <tag> -- <command...>  start one detached job in the remote repo root
#   scripts/vast.sh status [tag]               GPU, running jobs, and the tail of a job log
#   scripts/vast.sh fetch <repo-relative-path> copy a results directory back into this checkout
#   scripts/vast.sh budget                     remaining vast.ai credit and this instance's hourly price
#   scripts/vast.sh destroy                    delete the instance (stops all billing); fetch results first
set -euo pipefail

readonly SSH_TARGET="${VAST_SSH_TARGET:-root@ssh7.vast.ai}"
readonly SSH_PORT="${VAST_SSH_PORT:-30146}"
readonly SSH_KEY="${VAST_SSH_KEY:-$HOME/.ssh/sex}"
readonly REMOTE_ROOT="/root/glassbox"
readonly INSTANCE_ID="${VAST_INSTANCE_ID:-63146393}"
readonly API="https://console.vast.ai/api/v0"

readonly SSH_OPTS=(-i "$SSH_KEY" -o IdentitiesOnly=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new -o LogLevel=ERROR)

remote() { ssh "${SSH_OPTS[@]}" -p "$SSH_PORT" "$SSH_TARGET" "$@"; }

cmd_sync() {
  local ref="${1:-HEAD}" bundle
  bundle="$(mktemp -t glassbox).bundle"
  git bundle create "$bundle" "$ref" >/dev/null 2>&1
  remote "mkdir -p $REMOTE_ROOT/results $REMOTE_ROOT/activations $REMOTE_ROOT/data"
  scp -q "${SSH_OPTS[@]}" -P "$SSH_PORT" "$bundle" "$SSH_TARGET:$REMOTE_ROOT/glassbox.bundle"
  rm -f "$bundle"
  remote "set -e; cd $REMOTE_ROOT
    [ -d repo ] || git clone -q glassbox.bundle repo
    cd repo && git fetch -q ../glassbox.bundle '$ref' && git checkout -q --detach FETCH_HEAD
    for dir in activations data; do [ -L \$dir ] || { rm -rf \$dir; ln -s ../\$dir \$dir; }; done
    git log --oneline -1"
}

cmd_setup() {
  remote "set -e; cd $REMOTE_ROOT/repo
    command -v uv >/dev/null || pip install -q uv
    uv export --frozen --no-hashes --all-packages --no-emit-workspace > ../requirements-gpu.txt
    [ -d ../venv ] || uv venv -q --python 3.12 ../venv
    VIRTUAL_ENV=$REMOTE_ROOT/venv uv pip install -q --torch-backend auto -r ../requirements-gpu.txt
    VIRTUAL_ENV=$REMOTE_ROOT/venv uv pip install -q --no-deps -e ml -e agent
    ../venv/bin/python -c 'import torch, transformers, glassbox_ml, glassbox_agent; print(torch.__version__, torch.cuda.is_available(), transformers.__version__)'"
}

cmd_run() {
  local tag="$1"; shift
  [ "${1:-}" = "--" ] && shift
  [ $# -gt 0 ] || { echo "missing command" >&2; exit 2; }
  local command_line
  command_line="$(printf '%q ' "$@")"
  remote "if pgrep -f '^glassbox-job-' >/dev/null; then echo 'refusing: another job is running' >&2; exit 3; fi
    mkdir -p $REMOTE_ROOT/jobs && cat > $REMOTE_ROOT/jobs/$tag.sh" <<EOF
cd $REMOTE_ROOT/repo
export HF_HOME=$REMOTE_ROOT/hf PATH=$REMOTE_ROOT/venv/bin:\$PATH GLASSBOX_JOB=$tag
$command_line > $REMOTE_ROOT/results/$tag.log 2>&1
echo exit=\$? >> $REMOTE_ROOT/results/$tag.log
EOF
  remote "nohup bash -c 'exec -a glassbox-job-$tag bash $REMOTE_ROOT/jobs/$tag.sh' >/dev/null 2>&1 & echo started $tag"
}

cmd_status() {
  local tag="${1:-}"
  remote "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
    pgrep -af '^glassbox-job-' | head -3; free -g | sed -n 2p; df -h /root | tail -1
    if [ -n '$tag' ]; then tail -20 $REMOTE_ROOT/results/$tag.log 2>/dev/null; fi"
}

cmd_fetch() {
  local path="${1:?repo-relative path}"
  mkdir -p "$(dirname "$path")"
  rsync -a -e "ssh ${SSH_OPTS[*]} -p $SSH_PORT" "$SSH_TARGET:$REMOTE_ROOT/repo/$path" "$(dirname "$path")/"
  echo "fetched $path"
}

api_key() { tr -d '\n ' < "$HOME/.config/vastai/vast_api_key"; }

cmd_budget() {
  curl -s -m 20 -H "Authorization: Bearer $(api_key)" "$API/users/current/" \
    | python3 -c 'import json,sys; print("credit_usd", round(json.load(sys.stdin)["credit"], 2))'
  curl -s -m 20 -H "Authorization: Bearer $(api_key)" "$API/instances/$INSTANCE_ID/" \
    | python3 -c 'import json,sys; d=json.load(sys.stdin); i=d.get("instances", d) or {}; print("instance", i.get("id"), i.get("actual_status"), "usd_per_hour", round(i.get("dph_total") or 0, 3))'
}

cmd_destroy() {
  curl -s -m 30 -X DELETE -H "Authorization: Bearer $(api_key)" "$API/instances/$INSTANCE_ID/"
  echo
}

main() {
  local sub="${1:-}"; shift || true
  case "$sub" in
    sync) cmd_sync "$@" ;;
    setup) cmd_setup ;;
    run) cmd_run "$@" ;;
    status) cmd_status "$@" ;;
    fetch) cmd_fetch "$@" ;;
    budget) cmd_budget ;;
    destroy) cmd_destroy ;;
    *) sed -n '2,13p' "$0"; exit 2 ;;
  esac
}

main "$@"
