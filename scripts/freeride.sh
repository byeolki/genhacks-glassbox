#!/usr/bin/env bash
# Run Glassbox jobs on the home server "freeride" (CPU only; its GPU driver is down).
# Rules live in docs/context/home-server.md and on the host in ~/SERVER.md.
#
# Usage:
#   scripts/freeride.sh sync [ref]                 ship a local git ref (default HEAD) and check it out remotely
#   scripts/freeride.sh setup                      (re)install the Linux CPU venv from uv.lock
#   scripts/freeride.sh run <tag> -- <command...>  start one detached job; command runs in the remote repo root
#   scripts/freeride.sh status [tag]               running jobs, headroom, and the tail of a job log
#   scripts/freeride.sh fetch <repo-relative-path> copy a results directory back into this checkout
set -euo pipefail

readonly HOST="ssh.byeolki.me"
readonly REMOTE_ROOT="/data/projects/glassbox"
readonly IMAGE="glassbox-runner:1"
readonly JOB_MEMORY="6g"
readonly JOB_CPUS="8"
readonly MIN_AVAILABLE_GIB=7
readonly MAX_ROOT_USE_PERCENT=80
readonly MAX_LOAD=12

remote() { ssh -o ConnectTimeout=20 "$HOST" "$@"; }

container_name() { echo "job-glassbox-$1"; }

check_headroom() {
  remote "set -e
    available=\$(free -g | awk '/^Mem:/ {print \$7}')
    root_use=\$(df --output=pcent / | tail -1 | tr -dc 0-9)
    load=\$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)
    running=\$(docker ps --filter name=job- --format '{{.Names}}')
    echo \"available=\${available}GiB root=\${root_use}% load=\${load} running=[\${running}]\"
    if [ -n \"\$running\" ]; then echo 'refusing: another job- container is running' >&2; exit 3; fi
    if [ \"\$available\" -lt $MIN_AVAILABLE_GIB ]; then echo 'refusing: low memory' >&2; exit 3; fi
    if [ \"\$root_use\" -ge $MAX_ROOT_USE_PERCENT ]; then echo 'refusing: root disk too full' >&2; exit 3; fi
    if [ \"\$load\" -ge $MAX_LOAD ]; then echo 'refusing: load too high' >&2; exit 3; fi"
}

docker_run() {
  local name="$1"; shift
  remote "docker run -d --rm --name $name --memory $JOB_MEMORY --memory-swap $JOB_MEMORY --cpus $JOB_CPUS \
    -v $REMOTE_ROOT:/work -w /work/repo \
    -e HF_HOME=/work/cache/hf -e UV_CACHE_DIR=/work/cache/uv -e PYTHONDONTWRITEBYTECODE=1 \
    -e OMP_NUM_THREADS=$JOB_CPUS -e PATH=/work/venv-linux/bin:/usr/local/bin:/usr/bin:/bin \
    $IMAGE sh -c $(printf '%q' "$*")"
}

cmd_sync() {
  local ref="${1:-HEAD}" bundle
  bundle="$(mktemp -t glassbox).bundle"
  git bundle create "$bundle" "$ref" >/dev/null 2>&1
  scp -q "$bundle" "$HOST:$REMOTE_ROOT/glassbox.bundle"
  rm -f "$bundle"
  remote "set -e; cd $REMOTE_ROOT/repo
    git fetch -q ../glassbox.bundle '$ref:refs/remotes/bundle/synced' 2>/dev/null || git fetch -q ../glassbox.bundle
    git checkout -q --detach FETCH_HEAD
    for dir in activations data; do mkdir -p $REMOTE_ROOT/\$dir; [ -L \$dir ] || ln -s $REMOTE_ROOT/\$dir \$dir; done
    git log --oneline -1"
}

cmd_setup() {
  check_headroom
  docker_run "$(container_name setup)" \
    "uv export --frozen --no-hashes --all-packages --no-emit-workspace > /work/requirements-linux.txt \
     && rm -rf /work/venv-linux && uv venv -q /work/venv-linux \
     && VIRTUAL_ENV=/work/venv-linux uv pip install -q --torch-backend cpu -r /work/requirements-linux.txt \
     && VIRTUAL_ENV=/work/venv-linux uv pip install -q --no-deps -e ml -e agent \
     > /work/results/setup.log 2>&1; echo exit=\$? >> /work/results/setup.log"
  echo "started setup; poll with: scripts/freeride.sh status setup"
}

cmd_run() {
  local tag="$1"; shift
  [ "${1:-}" = "--" ] && shift
  [ $# -gt 0 ] || { echo "missing command" >&2; exit 2; }
  local command_line
  command_line="$(printf '%q ' "$@")"
  check_headroom
  docker_run "$(container_name "$tag")" \
    "$command_line > /work/results/$tag.log 2>&1; echo exit=\$? >> /work/results/$tag.log"
  echo "started $tag; poll with: scripts/freeride.sh status $tag"
}

cmd_status() {
  local tag="${1:-}"
  remote "docker ps --filter name=job- --format '{{.Names}} {{.Status}}'
    docker stats --no-stream --format '{{.Name}} {{.MemUsage}} {{.CPUPerc}}' \$(docker ps --filter name=job- -q) 2>/dev/null
    free -g | sed -n 2p; uptime
    if [ -n '$tag' ]; then tail -20 $REMOTE_ROOT/results/$tag.log 2>/dev/null; fi"
}

cmd_fetch() {
  local path="${1:?repo-relative path}"
  mkdir -p "$(dirname "$path")"
  rsync -a "$HOST:$REMOTE_ROOT/repo/$path" "$(dirname "$path")/"
  echo "fetched $path"
}

main() {
  local sub="${1:-}"; shift || true
  case "$sub" in
    sync) cmd_sync "$@" ;;
    setup) cmd_setup ;;
    run) cmd_run "$@" ;;
    status) cmd_status "$@" ;;
    fetch) cmd_fetch "$@" ;;
    *) sed -n '2,11p' "$0"; exit 2 ;;
  esac
}

main "$@"
