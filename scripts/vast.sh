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
#   scripts/vast.sh rent                       rent the cheapest reliable RTX 5090 and wait until SSH works
set -euo pipefail

readonly SSH_KEY="${VAST_SSH_KEY:-$HOME/.ssh/sex}"
# One shared state file in the main checkout, so worktrees see the same instance.
readonly STATE_FILE="${VAST_STATE_FILE:-/Users/byeolki/Documents/Competitions/genhacks/glassbox/.vast-instance}"
readonly IMAGE="pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime"
readonly CREDIT_FLOOR_USD="0.50"
readonly MAX_START_SECONDS=900

# The state file holds "<instance_id> <ssh_host> <ssh_port>" for the one live instance.
instance_field() { [ -f "$STATE_FILE" ] && awk -v n="$1" '{print $n}' "$STATE_FILE"; }
INSTANCE_ID="$(instance_field 1 || true)"
SSH_TARGET="root@$(instance_field 2 || true)"
SSH_PORT="$(instance_field 3 || true)"
readonly REMOTE_ROOT="/root/glassbox"
readonly API="https://console.vast.ai/api/v0"

readonly SSH_OPTS=(-i "$SSH_KEY" -o IdentitiesOnly=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new -o LogLevel=ERROR)

remote() {
  [ -n "$INSTANCE_ID" ] || { echo "no live instance; run: scripts/vast.sh rent" >&2; exit 4; }
  ssh "${SSH_OPTS[@]}" -p "$SSH_PORT" "$SSH_TARGET" "$@"
}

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
  echo "credit_usd $(credit_usd | cut -c1-5) floor_usd $CREDIT_FLOOR_USD"
  [ -n "$INSTANCE_ID" ] || { echo "instance none"; return 0; }
  curl -s -m 20 -H "Authorization: Bearer $(api_key)" "$API/instances/$INSTANCE_ID/" \
    | python3 -c 'import json,sys; d=json.load(sys.stdin); i=d.get("instances", d) or {}; print("instance", i.get("id"), i.get("actual_status"), "usd_per_hour", round(i.get("dph_total") or 0, 3))'
}

cmd_destroy() {
  [ -n "$INSTANCE_ID" ] || { echo "no live instance" >&2; exit 4; }
  curl -s -m 30 -X DELETE -H "Authorization: Bearer $(api_key)" "$API/instances/$INSTANCE_ID/"
  echo
  rm -f "$STATE_FILE"
}

credit_usd() {
  curl -s -m 20 -H "Authorization: Bearer $(api_key)" "$API/users/current/" | python3 -c 'import json,sys; print(json.load(sys.stdin)["credit"])'
}

cmd_rent() {
  [ -z "$INSTANCE_ID" ] || { echo "instance $INSTANCE_ID is already live; destroy it first" >&2; exit 3; }
  local credit offers offer_id contract deadline info host port
  credit="$(credit_usd)"
  python3 -c "import sys; sys.exit(0 if float('$credit') > $CREDIT_FLOOR_USD + 0.5 else 1)" \
    || { echo "refusing: credit \$$credit is too close to the \$$CREDIT_FLOOR_USD floor" >&2; exit 3; }
  offers="$(curl -s -m 20 -G -H "Authorization: Bearer $(api_key)" "$API/bundles/" --data-urlencode \
    'q={"gpu_name":{"eq":"RTX 5090"},"rentable":{"eq":true},"num_gpus":{"eq":1},"reliability2":{"gte":0.98},"cpu_ram":{"gte":28000},"cuda_max_good":{"gte":12.8},"inet_down":{"gte":400},"order":[["dph_total","asc"]],"limit":20,"type":"on-demand"}')"
  for offer_id in $(echo "$offers" | python3 -c 'import json,sys; ok=[o for o in json.load(sys.stdin).get("offers", []) if "China" not in (o.get("geolocation") or "") and not (o.get("geolocation") or "").endswith("CN")]; [print(o["id"]) for o in ok[:5]]'); do
    contract="$(curl -s -m 30 -X PUT -H "Authorization: Bearer $(api_key)" -H "Content-Type: application/json" "$API/asks/$offer_id/" \
      -d "{\"client_id\":\"me\",\"image\":\"$IMAGE\",\"disk\":60,\"label\":\"glassbox\",\"runtype\":\"ssh_direct ssh_proxy\"}" \
      | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("new_contract") or "")')"
    [ -n "$contract" ] || continue
    echo "rented offer $offer_id as instance $contract; waiting for SSH"
    deadline=$((SECONDS + MAX_START_SECONDS))
    while [ $SECONDS -lt $deadline ]; do
      info="$(curl -s -m 20 -H "Authorization: Bearer $(api_key)" "$API/instances/$contract/" \
        | python3 -c 'import json,sys; d=json.load(sys.stdin); i=d.get("instances", d) or {}; print(i.get("actual_status") or "", i.get("ssh_host") or "", i.get("ssh_port") or "")')"
      read -r status host port <<<"$info"
      if [ "$status" = "running" ] && ssh "${SSH_OPTS[@]}" -o BatchMode=yes -p "$port" "root@$host" true 2>/dev/null; then
        echo "$contract $host $port" > "$STATE_FILE"
        echo "ready: instance $contract root@$host -p $port"
        return 0
      fi
      sleep 20
    done
    echo "instance $contract did not start in time; destroying it" >&2
    curl -s -m 30 -X DELETE -H "Authorization: Bearer $(api_key)" "$API/instances/$contract/" >/dev/null
  done
  echo "no offer started; report to Aside" >&2
  exit 5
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
    rent) cmd_rent ;;
    *) sed -n '2,14p' "$0"; exit 2 ;;
  esac
}

main "$@"
