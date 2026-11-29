#!/usr/bin/env bash
# R-B1: install the retry-contract runtime into the five Turnstone servers.
#
#   rb1-runtime.sh --check                 read-only: verify staged bytes, print the plan
#   rb1-runtime.sh --apply                 install two slots, re-point five units, restart
#   rb1-runtime.sh --rollback [--state D]  return all five units to their original slots
#   rb1-runtime.sh --status                print the transaction, if any, and the live slots
#
# Nothing here touches Switchyard, the settings store or any routing config. The
# setting stays ABSENT after this script: it only makes the key readable.
#
# Three properties this script is built around, each of which was a defect in the
# first revision and each of which has a failure-injection test in test_rb1_runtime.py:
#
#   1. A transaction is FINDABLE. --apply writes a pointer file naming its state
#      directory before it changes anything, so a later --rollback (a separate
#      invocation, possibly after a crash or a reboot) can find the backups it must
#      restore. The first revision derived the path from the current clock, so
#      --rollback always looked in a directory that had never existed.
#
#   2. A REFUSAL ROLLS BACK. Every in-transaction failure -- explicit die(), an
#      unchecked command returning non-zero, a unit that never becomes healthy --
#      runs the same rollback path. The first revision trapped only ERR, so a die()
#      exited with slots installed and drop-ins half-written.
#
#   3. ONE UNIT AT A TIME. Restart is sequential with a health gate between units,
#      in both directions. systemctl restarts a list in parallel, which took the
#      whole fleet down at once; a five-server control plane has no business doing
#      that to install a retry detail.
#
# The unit drop-in is per-instance on purpose. A turnstone-node@ template drop-in
# would also move every other instance on any later systemd operation; five
# explicit files cannot do that.
set -Eeuo pipefail

RB1_STATE_ROOT=${RB1_STATE_ROOT:-/var/lib/turnstone}
RB1_OVL=${RB1_OVL:-/opt/turnstone-overlays}
RB1_DROPIN_ROOT=${RB1_DROPIN_ROOT:-/etc/systemd/system}
RB1_STAGE=${RB1_STAGE:-${STAGE:-/var/tmp/p4-20261129/rb1/out}}
RB1_OWNER=${RB1_OWNER-turnstone:turnstone}
RB1_SYSTEMCTL=${RB1_SYSTEMCTL:-systemctl}
RB1_CURL=${RB1_CURL:-curl}
RB1_JOURNALCTL=${RB1_JOURNALCTL:-journalctl}
# Per-unit health gate. Five units, sequential: worst case ~5x this plus restarts.
# (An earlier packet stated 900 s; the gate has always been 90 s per unit.)
RB1_WAIT=${RB1_WAIT:-90}
RB1_PYTHON=${RB1_PYTHON:-/opt/turnstone-venv-v194/bin/python}
# Payload that this script is allowed to execute from. The operator installs the
# directory root-owned (0755 dirs / 0644 files) and verifies SHA256SUMS; running
# this file from a writable staging path is refused, because the privileged half of
# this programme must not execute bytes any unprivileged account can rewrite.
RB1_INSTALL_DIR=${RB1_INSTALL_DIR:-/usr/local/lib/turnstone-rb1}
# Shipped beside this script and installed with it; the installer refuses a stage it
# cannot prove has the pacing ladder, so it must be present at install time too.
RB1_SELF_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
RB1_PACING_PROBE=${RB1_PACING_PROBE:-$RB1_SELF_DIR/probe_pacing.py}
RB1_SETTING_PROBE=${RB1_SETTING_PROBE:-$RB1_SELF_DIR/probe_setting.py}
# The stage is only a source of bytes; these pins are what make it a source of
# TRUSTED bytes. Each manifest is pinned as a whole document and by entry count, so
# an added or removed file is a refusal even if every listed file still hashes.
PIN_MANIFEST_A=ed4ca744c0fb3c60c3e44074c8c65fb92f707191f004d09a064113094198a410
PIN_MANIFEST_B=12a7afee3cec8be0487943f5313689455b144b40a990baeb57bc6d014165c7c8
PIN_INVENTORY=516

SLOT_A=turnstone-v1.9.4-rb1-5776e0453a8cab67
SLOT_B=turnstone-v1.9.4-rb1-bd249efb662dca89
BASE_A=turnstone-v1.9.4-5776e0453a8cab67
BASE_B=turnstone-v1.9.4-bd249efb662dca89
DROPIN_NAME=99z-rb1-retry-scope.conf
SETTING_KEY=model.sdk_retry_suppressed_origins

# The four retry files must be byte-identical in both slots.
PIN_PROVIDERS=77e214cd78fbd00d17f8e2766b7efcb4d2ed5ebaf34d51ac604baa9a015d2196
PIN_RETRY=724f831c4c199cd9453d18ed6abdb0ee1f32db6672f3850caa21feec38649206
PIN_SETTINGS=bdb7efc760ff451e59d0fe550183e26be2cae9e1ad2b725c2791033e6350a5aa
PIN_SERVER=c254624814dd6275ad931553cf4301322f0d08f1272fa289be06deefa2f4b398

# unit:port:the-per-instance-drop-in-that-must-survive-this-change
UNITS_A=("turnstone-server:8080:" "turnstone-node@2:8082:" "turnstone-node@4:8084:")
UNITS_B=("turnstone-node@3:8083:99a-history-boundary.conf" "turnstone-node@5:8085:99a-history-boundary.conf")
ALL_UNITS=(turnstone-node@2 turnstone-node@3 turnstone-node@4 turnstone-node@5 turnstone-server)

POINTER=$RB1_STATE_ROOT/rb1-current

# Test mode is honoured only for a sandbox state root: it relaxes the root and
# install-path gates so the refusal logic can be exercised unprivileged. A
# production run (state root /var/lib/turnstone) can never enter it, so the pins
# and the trusted-path gate cannot be relaxed by setting an environment variable.
test_mode() { [ "${RB1_TEST_MODE:-0}" = 1 ] && [ "${RB1_STATE_ROOT:-}" != /var/lib/turnstone ]; }

if test_mode; then
  PIN_PROVIDERS=${TEST_PIN_PROVIDERS:-$PIN_PROVIDERS}
  PIN_RETRY=${TEST_PIN_RETRY:-$PIN_RETRY}
  PIN_SETTINGS=${TEST_PIN_SETTINGS:-$PIN_SETTINGS}
  PIN_SERVER=${TEST_PIN_SERVER:-$PIN_SERVER}
  PIN_MANIFEST_A=${TEST_PIN_MANIFEST_A:-$PIN_MANIFEST_A}
  PIN_MANIFEST_B=${TEST_PIN_MANIFEST_B:-$PIN_MANIFEST_B}
  PIN_INVENTORY=${TEST_PIN_INVENTORY:-$PIN_INVENTORY}
fi

TMP=$(mktemp -d /tmp/rb1.XXXXXX)
trap 'rm -rf -- "$TMP"' EXIT

TXN_ARMED=0
TXN_DIR=""
RB1_IN_ROLLBACK=0

say() { printf '%s\n' "$*"; }
warn() { printf '%s\n' "$*" >&2; }

# A refusal. If a transaction is open, the refusal carries the rollback with it --
# that is the whole point: the operator must never be left holding a half-installed
# fleet because an explicit check said no.
die() {
  local msg=$*
  if [ "$RB1_IN_ROLLBACK" = 1 ] || [ "$TXN_ARMED" != 1 ] || [ -z "$TXN_DIR" ]; then
    warn "REFUSED: $msg"
    exit 1
  fi
  warn "REFUSED: $msg"
  warn "rollback follows; the transaction stays on disk at $TXN_DIR"
  RB1_IN_ROLLBACK=1
  set +e
  rollback_transaction "$TXN_DIR"
  local rc=$?
  if [ $rc = 0 ]; then
    warn "rolled back cleanly"
  else
    warn "ROLLBACK INCOMPLETE (rc=$rc); state preserved at $TXN_DIR"
  fi
  exit 1
}

want_root() { test_mode && return 0; [ "$(id -u)" = 0 ] || die "must run as root (install dir is root-owned)"; }

# --------------------------------------------------------------------------
# Trust boundary
# --------------------------------------------------------------------------
# The privileged half of this programme must not execute bytes that any other
# account can rewrite. Three independent gates: the file being executed lives in
# the root-owned payload directory, nothing in that directory is group/other
# writable, and the directory's own SHA256SUMS still verifies.
assert_no_group_write() { # path label
  local p=$1 label=$2 m gw ow
  [ -e "$p" ] || die "$label is missing: $p"
  m=$(stat -c '%a' "$p")
  gw=${m: -2:1}
  ow=${m: -1:1}
  if (( 8#$gw & 2 )) || (( 8#$ow & 2 )); then
    die "$label is group/other-writable (mode $m): $p"
  fi
}

assert_payload_trusted() {
  local p
  if test_mode; then return 0; fi
  [ "$RB1_SELF_DIR" = "$RB1_INSTALL_DIR" ] \
    || die "refusing to execute from $RB1_SELF_DIR; install the payload to $RB1_INSTALL_DIR first"
  for p in rb1-runtime.sh probe_pacing.py probe_setting.py SHA256SUMS; do
    assert_no_group_write "$RB1_SELF_DIR/$p" "installed payload"
  done
  assert_no_group_write "$RB1_SELF_DIR" "installed payload directory"
  ( cd "$RB1_SELF_DIR" && sha256sum -c --quiet SHA256SUMS ) \
    || die "installed payload fails its own SHA256SUMS"
}

# The stage is a source of bytes only. Its identity is two facts: the manifest
# document's digest, and the number of entries that document declares.
check_manifest_pin() { # dir want-sha want-count
  local dir=$1 want=$2 wantn=$3 got n
  got=$(sha256sum "$dir/MANIFEST.sha256" | cut -d' ' -f1)
  [ "$got" = "$want" ] || die "$dir/MANIFEST.sha256 is $got, pinned $want"
  n=$(wc -l < "$dir/MANIFEST.sha256")
  [ "$n" -eq "$wantn" ] || die "$dir/MANIFEST.sha256 lists $n entries, pinned $wantn"
}

check_inventory() { # dir
  local dir=$1 extra missing
  ( cd "$dir" && awk '{print $2}' MANIFEST.sha256 | sed 's|^\*||' | sort ) > "$TMP/list"
  ( cd "$dir" && find . -type f ! -path './__pycache__/*' ! -path '*/__pycache__/*' \
      ! -name MANIFEST.sha256 ! -name PATCH-NOTE.json ! -name RB1-MANIFEST.txt \
      -printf '%P\n' | sort ) > "$TMP/actual"
  extra=$(comm -13 "$TMP/list" "$TMP/actual" | head -5)
  [ -z "$extra" ] || die "$dir contains files its manifest does not list: $extra"
  missing=$(comm -23 "$TMP/list" "$TMP/actual" | head -5)
  [ -z "$missing" ] || die "$dir is missing manifest entries: $missing"
}

# --------------------------------------------------------------------------
# Live pre-flight
# --------------------------------------------------------------------------
current_slot_of() { # unit -> slot name (empty if unreadable)
  local got
  got=$("$RB1_SYSTEMCTL" show "$1" -p ExecStart --value 2>/dev/null | grep -o 'PYTHONPATH=[^ ]*' | head -1)
  got=${got#PYTHONPATH=$RB1_OVL/}
  printf '%s' "$got"
}

# Drain gate: a unit that is running, thinking, evaluating or waiting for
# attention is not safe to restart. Unreadable metrics are a refusal, not a pass.
assert_idle() { # unit port
  local unit=$1 port=$2 body busy
  body=$("$RB1_CURL" -s --max-time 5 "http://127.0.0.1:$port/metrics") \
    || die "$unit :$port /metrics unreadable; refusing without a drain check"
  busy=$(printf '%s\n' "$body" | awk '/^turnstone_workstreams_by_state\{(state="(running|thinking|evaluation|attention)")/ {s+=$2} END{print s+0}')
  [ "${busy:-0}" = 0 ] || die "$unit :$port has $busy active workstream(s); drain before R-B1"
}

declare -A BASE_OF=()

# Reads the ACTUAL base slot of every unit (never an assumption), proves the
# effective retry-scope setting is empty, and proves every unit is drained.
preflight_live() {
  local spec unit port slot out rc
  for spec in "${UNITS_A[@]}" "${UNITS_B[@]}"; do
    IFS=: read -r unit port _ <<<"$spec"
    slot=$(current_slot_of "$unit")
    case "$slot" in
      "$SLOT_A"|"$SLOT_B") die "$unit is already on $slot; an earlier apply was never rolled back" ;;
    esac
    [ -n "$slot" ] || die "$unit has no readable PYTHONPATH in ExecStart; refusing to guess its base"
    [ -d "$RB1_OVL/$slot" ] || die "$unit's current slot $slot does not exist under $RB1_OVL"
    BASE_OF[$unit]=$slot
  done

  out=$("$RB1_PYTHON" "$RB1_SETTING_PROBE" 2>&1); rc=$?
  [ "$rc" = 0 ] || die "cannot read $SETTING_KEY (probe rc=$rc): $out"
  case "$(printf '%s' "$out" | tr -d '[:space:]')" in
    ''|'[]'|'null') : ;;
    *) die "$SETTING_KEY is already set: $out" ;;
  esac

  for spec in "${UNITS_A[@]}" "${UNITS_B[@]}"; do
    IFS=: read -r unit port _ <<<"$spec"
    assert_idle "$unit" "$port"
  done
  say "preflight ok: actual bases recorded, $SETTING_KEY absent, all five units drained"
}

# An unhandled non-zero command is a failure like any other. Without this the shell
# would simply exit under `set -e`, leaving the fleet half-installed -- the same
# outcome as an explicit die(), arrived at silently.
on_err() {
  local rc=$1 line=$2
  if [ "$TXN_ARMED" = 1 ] && [ "$RB1_IN_ROLLBACK" != 1 ]; then
    die "command failed (rc=$rc) at line $line"
  fi
  exit "$rc"
}
trap 'on_err $? $LINENO' ERR

slot_for_unit() { # unit
  local spec
  for spec in "${UNITS_A[@]}"; do
    [ "${spec%%:*}" = "$1" ] && { printf '%s' "$SLOT_A"; return 0; }
  done
  for spec in "${UNITS_B[@]}"; do
    [ "${spec%%:*}" = "$1" ] && { printf '%s' "$SLOT_B"; return 0; }
  done
  return 1
}

port_for_unit() {
  local spec
  for spec in "${UNITS_A[@]}" "${UNITS_B[@]}"; do
    IFS=: read -r u p _ <<<"$spec"
    [ "$u" = "$1" ] && { printf '%s' "$p"; return 0; }
  done
  return 1
}

# --------------------------------------------------------------------------
# Transaction bookkeeping
# --------------------------------------------------------------------------
phase_of() { # dir
  sed -n 's/^phase=//p' "$1/TXN" 2>/dev/null | head -1
}

write_phase() { # dir phase
  printf 'stamp=%s\nphase=%s\n' "$(basename "$1")" "$2" > "$1/TXN"
}

resolve_state() { # [explicit-dir]
  local explicit=${1:-}
  if [ -n "$explicit" ]; then
    [ -d "$explicit" ] || die "no such state directory: $explicit"
    [ -f "$explicit/TXN" ] || die "$explicit is not an R-B1 transaction (no TXN file)"
    printf '%s' "$explicit"
    return 0
  fi
  [ -f "$POINTER" ] || die "no R-B1 transaction recorded at $POINTER (nothing to roll back)"
  local dir
  dir=$(head -1 "$POINTER")
  [ -n "$dir" ] || die "$POINTER is empty"
  [ -d "$dir" ] || die "the recorded transaction $dir is missing (was the volume lost?)"
  [ -f "$dir/TXN" ] || die "the recorded transaction $dir has no TXN file"
  printf '%s' "$dir"
}

# --------------------------------------------------------------------------
# Pre-flight
# --------------------------------------------------------------------------
verify_stage() {
  local n p want_manifest
  # Only a stage that no other account can rewrite is a valid source of bytes.
  assert_no_group_write "$RB1_STAGE" "stage root"
  local writable
  writable=$(find "$RB1_STAGE" -perm /022 -print -quit)
  [ -z "$writable" ] || die "stage contains a group/other-writable entry: $writable"
  for n in "$SLOT_A" "$SLOT_B"; do
    [ -d "$RB1_STAGE/$n/turnstone" ] || die "staged slot missing: $RB1_STAGE/$n"
    case "$n" in "$SLOT_A") want_manifest=$PIN_MANIFEST_A ;; *) want_manifest=$PIN_MANIFEST_B ;; esac
    check_manifest_pin "$RB1_STAGE/$n" "$want_manifest" "$PIN_INVENTORY"
    check_inventory "$RB1_STAGE/$n"
    for p in "turnstone/core/providers/__init__.py:$PIN_PROVIDERS" \
             "turnstone/core/providers/_retry_scope.py:$PIN_RETRY" \
             "turnstone/core/settings_registry.py:$PIN_SETTINGS" \
             "turnstone/server.py:$PIN_SERVER"; do
      local f=${p%%:*} h=${p##*:} got
      got=$(sha256sum "$RB1_STAGE/$n/$f" | cut -d' ' -f1)
      [ "$got" = "$h" ] || die "$n/$f is $got, pinned $h"
    done
    # The whole tree must match its own manifest; anything else is a moved slot.
    ( cd "$RB1_STAGE/$n" && sha256sum -c --quiet MANIFEST.sha256 ) \
      || die "$n fails its MANIFEST.sha256"
    # The retry contract is TWO mechanisms, and the pin above only covers the first:
    # the SDK-retry suppression module is one file, while the Retry-After pacing
    # ladder and its cancellation vehicle are spread across completion_recovery.py
    # and two functions of session.py. A slot could satisfy every pin and still have
    # lost the pacing half, so it is proved by import and AST rather than by hash.
    [ -x "$RB1_PYTHON" ] || die "no interpreter at $RB1_PYTHON; cannot verify the pacing machinery"
    # Prove the slot for the ACCOUNT THAT WILL RUN IT. Root's own import path
    # proves nothing about the service user; the probe also refuses to run as root.
    if [ "$(id -u)" = 0 ] && ! test_mode && [ -n "${RB1_PROBE_USER:-turnstone}" ]; then
      ( cd / && runuser -u "$RB1_PROBE_USER" -- env PYTHONPATH="$RB1_STAGE/$n" \
          "$RB1_PYTHON" "$RB1_PACING_PROBE" "$RB1_STAGE/$n" ) \
        || die "$n fails the Retry-After pacing / cancellation probe as $RB1_PROBE_USER"
    else
      ( cd / && PYTHONPATH="$RB1_STAGE/$n" "$RB1_PYTHON" "$RB1_PACING_PROBE" "$RB1_STAGE/$n" ) \
        || die "$n fails the Retry-After pacing / cancellation probe"
    fi
  done
  say "stage ok: 2 slots, manifest digest+inventory pinned, 4 file pins each, pacing+cancellation proved"
}

unit_execstart() { # slot port
  printf '/usr/bin/env PYTHONPATH=%s/%s /opt/turnstone-venv-v194/bin/turnstone-server --host 127.0.0.1 --port %s' \
    "$RB1_OVL" "$1" "$2"
}

verify_execstart() { # unit expected-slot
  local unit=$1 slot=$2 got
  got=$("$RB1_SYSTEMCTL" show "$unit" -p ExecStart --value | grep -o 'PYTHONPATH=[^ ]*' | head -1)
  [ "$got" = "PYTHONPATH=$RB1_OVL/$slot" ] || die "$unit is running $got, wanted $RB1_OVL/$slot"
}

wait_ready() { # port seconds
  local port=$1 deadline=$((SECONDS + $2))
  while [ $SECONDS -lt $deadline ]; do
    if "$RB1_CURL" -sf --max-time 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then return 0; fi
    sleep 1
  done
  return 1
}

check_live() { # slot-a slot-b
  local spec unit port slot got
  for spec in "${UNITS_A[@]}"; do
    IFS=: read -r unit port _ <<<"$spec"; slot=$1
    got=$("$RB1_SYSTEMCTL" show "$unit" -p ExecStart --value | grep -o 'PYTHONPATH=[^ ]*' | head -1)
    [ "$got" = "PYTHONPATH=$RB1_OVL/$slot" ] || return 1
    "$RB1_CURL" -sf --max-time 3 "http://127.0.0.1:$port/health" >/dev/null || return 1
  done
  for spec in "${UNITS_B[@]}"; do
    IFS=: read -r unit port _ <<<"$spec"; slot=$2
    got=$("$RB1_SYSTEMCTL" show "$unit" -p ExecStart --value | grep -o 'PYTHONPATH=[^ ]*' | head -1)
    [ "$got" = "PYTHONPATH=$RB1_OVL/$slot" ] || return 1
    "$RB1_CURL" -sf --max-time 3 "http://127.0.0.1:$port/health" >/dev/null || return 1
  done
  return 0
}

# --------------------------------------------------------------------------
# Drop-ins
# --------------------------------------------------------------------------
write_dropin() { # unit slot port
  local unit=$1 slot=$2 port=$3 dir="$RB1_DROPIN_ROOT/$1.service.d"
  install -d -m 0755 "$dir"
  cat > "$dir/$DROPIN_NAME" <<CONF
# R-B1 retry contract runtime. Installed $(date -u +%Y-%m-%dT%H:%M:%SZ).
# Written per instance on purpose: a template drop-in would also move instances
# that are not part of this change on any later systemd operation.
[Service]
Environment=PYTHONPATH=$RB1_OVL/$slot
ExecStart=
ExecStart=$(unit_execstart "$slot" "$port")
CONF
  say "  wrote $dir/$DROPIN_NAME -> $slot :$port"
}

# Which drop-in files existed before this transaction, per unit. Recorded as data,
# not inferred later from "did the backup file copy": a failed copy used to read as
# "nothing existed", and rollback would then delete a file that had been there.
record_existing() { # unit state-dir
  local unit=$1 dir="$RB1_DROPIN_ROOT/$1.service.d" f
  install -d -m 0755 "$2/units/$unit"
  : > "$2/units/$unit/files.lst"
  [ -d "$dir" ] || return 0
  for f in "$dir"/*; do
    [ -f "$f" ] || continue
    basename "$f" >> "$2/units/$unit/files.lst"
    cp -p "$f" "$2/units/$unit/"
  done
}

# --------------------------------------------------------------------------
# Restart, one unit at a time
# --------------------------------------------------------------------------
restart_sequence() { # label slot-a slot-b : dies (and therefore rolls back) on any failure
  local label=$1 want_a=$2 want_b=$3 spec unit port
  for spec in "${UNITS_A[@]}"; do
    IFS=: read -r unit port _ <<<"$spec"
    say "  [$label] $unit"
    "$RB1_SYSTEMCTL" restart "$unit"
    wait_ready "$port" "$RB1_WAIT" || die "$unit did not answer /health on :$port within ${RB1_WAIT}s"
    verify_execstart "$unit" "$want_a"
    say "  [$label] $unit ok :$port"
  done
  for spec in "${UNITS_B[@]}"; do
    IFS=: read -r unit port _ <<<"$spec"
    say "  [$label] $unit"
    "$RB1_SYSTEMCTL" restart "$unit"
    wait_ready "$port" "$RB1_WAIT" || die "$unit did not answer /health on :$port within ${RB1_WAIT}s"
    verify_execstart "$unit" "$want_b"
    say "  [$label] $unit ok :$port"
  done
}

# Rollback must not call die(): a failure here is collected, not escalated, or the
# recovery path could recurse into itself.
restart_sequence_soft() { # label txn-dir ; returns non-zero if any unit is not healthy
  local label=$1 txn=$2 spec unit port rc=0 got want
  for spec in "${UNITS_A[@]}" "${UNITS_B[@]}"; do
    IFS=: read -r unit port _ <<<"$spec"
    # The base this transaction RECORDED for the unit before it changed anything.
    # A recorded base that is missing means the transaction cannot be trusted to
    # restore that unit, so it is an error, not a guess at BASE_A/BASE_B.
    if [ -f "$txn/units/$unit/base" ]; then
      want=$(cat "$txn/units/$unit/base")
    else
      want=""
    fi
    if [ -z "$want" ]; then
      warn "  [$label] $unit has no recorded base in $txn; refusing to guess"
      rc=1
      continue
    fi
    say "  [$label] $unit"
    "$RB1_SYSTEMCTL" restart "$unit" || { warn "  [$label] $unit restart failed"; rc=1; continue; }
    if ! wait_ready "$port" "$RB1_WAIT"; then
      warn "  [$label] $unit NOT healthy on :$port"
      rc=1
      continue
    fi
    got=$("$RB1_SYSTEMCTL" show "$unit" -p ExecStart --value | grep -o 'PYTHONPATH=[^ ]*' | head -1)
    if [ "$got" != "PYTHONPATH=$RB1_OVL/$want" ]; then
      warn "  [$label] $unit is $got, wanted $RB1_OVL/$want"
      rc=1
      continue
    fi
    say "  [$label] $unit ok :$port"
  done
  return $rc
}

# --------------------------------------------------------------------------
# Rollback
# --------------------------------------------------------------------------
slot_still_referenced() { # slot
  local unit
  for unit in "${ALL_UNITS[@]}"; do
    if "$RB1_SYSTEMCTL" show "$unit" -p ExecStart --value 2>/dev/null \
         | grep -q "PYTHONPATH=$RB1_OVL/$1"; then
      return 0
    fi
  done
  return 1
}

rollback_transaction() { # dir
  local dir=$1 unit f dir2 rc=0
  [ -f "$dir/TXN" ] || { warn "rollback: $dir has no TXN"; return 2; }
  local phase; phase=$(phase_of "$dir" 2>/dev/null || echo missing)
  if [ "$phase" = rolled-back ]; then
    say "transaction $dir is already rolled back; nothing to do"
    return 0
  fi
  write_phase "$dir" rollback-start
  # Recovery is best-effort and must reach its end: a single failed restore is
  # reported and carried in the return code, never abandoned half way.
  set +e

  # 1. Restore exactly the drop-ins that existed, and remove the ones that did not.
  #    A missing backup is a RESTORE FAILURE: it is counted, not skipped, or the
  #    transaction could report "rolled back cleanly" with a drop-in missing.
  for unit in "${ALL_UNITS[@]}"; do
    dir2="$RB1_DROPIN_ROOT/$unit.service.d"
    install -d -m 0755 "$dir2" || { warn "  rollback: cannot create $dir2"; rc=1; }
    rm -f "$dir2/$DROPIN_NAME"
    if [ -f "$dir/units/$unit/files.lst" ]; then
      while IFS= read -r f; do
        [ -n "$f" ] || continue
        if [ ! -f "$dir/units/$unit/$f" ]; then
          warn "  rollback: backup of $unit/$f is missing"
          rc=1
          continue
        fi
        install -m 0644 "$dir/units/$unit/$f" "$dir2/$f" || { warn "  rollback: cannot restore $unit/$f"; rc=1; continue; }
        say "  restored $unit/$f"
      done < "$dir/units/$unit/files.lst"
    fi
  done

  "$RB1_SYSTEMCTL" daemon-reload || { warn "  rollback: daemon-reload failed"; rc=1; }

  # 2. Back to the original slots, one unit at a time.
  RB1_IN_ROLLBACK=1
  restart_sequence_soft rollback "$dir" || rc=1

  # 3. Remove only the slots this transaction created, and only once no unit is
  #    pointed at them. A directory still named by a failing unit's ExecStart is
  #    left in place: deleting it under a live process breaks lazy imports.
  if [ -f "$dir/slots.lst" ]; then
    while IFS= read -r f; do
      [ -n "$f" ] || continue
      if slot_still_referenced "$f"; then
        warn "  rollback: keeping $f (a unit still references it)"
        rc=1
        continue
      fi
      if [ -d "$RB1_OVL/$f" ]; then
        rm -rf "${RB1_OVL:?}/$f"
        say "  removed installed slot $f"
      fi
    done < "$dir/slots.lst"
  fi

  if [ $rc = 0 ]; then
    write_phase "$dir" rolled-back
    say "rollback complete: all five healthy on their original slots"
  else
    write_phase "$dir" rollback-incomplete
    warn "ROLLBACK INCOMPLETE: state preserved at $dir"
  fi
  RB1_IN_ROLLBACK=0
  set -e
  return $rc
}

# --------------------------------------------------------------------------
# Verbs
# --------------------------------------------------------------------------
verb_check() {
  verify_stage
  say "plan (nothing changed):"
  local spec unit port
  for spec in "${UNITS_A[@]}"; do
    IFS=: read -r unit port _ <<<"$spec"; say "  $unit :$port  -> $SLOT_A"
  done
  for spec in "${UNITS_B[@]}"; do
    IFS=: read -r unit port _ <<<"$spec"; say "  $unit :$port  -> $SLOT_B"
  done
  if [ -f "$POINTER" ]; then
    say "transaction on record: $(head -1 "$POINTER") phase=$(phase_of "$(head -1 "$POINTER")" 2>/dev/null)"
  else
    say "transaction on record: none"
  fi
  if check_live "$SLOT_A" "$SLOT_B" 2>/dev/null; then
    say "current: already on the R-B1 slots"
  elif check_live "$BASE_A" "$BASE_B" 2>/dev/null; then
    say "current: on the original slots (expected before --apply)"
  else
    say "current: mixed or unknown; run --status"
  fi
}

verb_status() {
  local spec unit port slot got
  if [ -f "$POINTER" ]; then
    local dir; dir=$(head -1 "$POINTER")
    say "transaction: $dir  phase=$(phase_of "$dir" 2>/dev/null || echo missing)"
  else
    say "transaction: none"
  fi
  for spec in "${UNITS_A[@]}" "${UNITS_B[@]}"; do
    IFS=: read -r unit port _ <<<"$spec"
    got=$("$RB1_SYSTEMCTL" show "$unit" -p ExecStart --value 2>/dev/null | grep -o 'PYTHONPATH=[^ ]*' | head -1)
    say "  $unit :$port  ${got:-<no ExecStart>}"
  done
}

verb_apply() {
  want_root
  assert_payload_trusted
  verify_stage

  if [ -f "$POINTER" ]; then
    local prev; prev=$(head -1 "$POINTER")
    local pphase; pphase=$(phase_of "$prev" 2>/dev/null || echo missing)
    if [ "$pphase" != rolled-back ]; then
      die "an unfinished transaction is on record at $prev (phase=$pphase); run --rollback first"
    fi
  fi

  # Pre-flight that can refuse without leaving state behind, so it runs before the
  # transaction exists. A refusal after the pointer is written would otherwise
  # leave an empty transaction that blocks the next attempt.
  local n spec unit port
  for n in "$SLOT_A" "$SLOT_B"; do
    [ -d "$RB1_OVL/$n" ] && die "$RB1_OVL/$n already exists"
  done
  # Actual bases, effective-empty setting, and drain -- all before any change.
  preflight_live

  local stamp; stamp=$(date -u +%Y%m%dT%H%M%SZ)
  TXN_DIR=$RB1_STATE_ROOT/rb1-$stamp
  [ -e "$TXN_DIR" ] && die "$TXN_DIR already exists"
  install -d -m 0755 "$TXN_DIR"
  # The pointer is written BEFORE anything changes: that is what makes this
  # transaction recoverable by a later, separate invocation.
  printf '%s\n' "$TXN_DIR" > "$POINTER"
  write_phase "$TXN_DIR" applying

  : > "$TXN_DIR/slots.lst"
  for spec in "${UNITS_A[@]}" "${UNITS_B[@]}"; do
    IFS=: read -r unit _ _ <<<"$spec"
    record_existing "$unit" "$TXN_DIR"
    # Record the base read from the live unit, so rollback restores the state that
    # actually existed rather than the state this script assumed.
    printf '%s\n' "${BASE_OF[$unit]}" > "$TXN_DIR/units/$unit/base"
  done
  say "previous drop-ins and actual bases recorded in $TXN_DIR/units"

  TXN_ARMED=1

  cp -a "$RB1_STAGE/$SLOT_A" "$RB1_OVL/$SLOT_A"
  printf '%s\n' "$SLOT_A" >> "$TXN_DIR/slots.lst"
  cp -a "$RB1_STAGE/$SLOT_B" "$RB1_OVL/$SLOT_B"
  printf '%s\n' "$SLOT_B" >> "$TXN_DIR/slots.lst"

  if [ -n "$RB1_OWNER" ]; then
    chown -R "$RB1_OWNER" "$RB1_OVL/$SLOT_A" "$RB1_OVL/$SLOT_B"
  fi
  for n in "$SLOT_A" "$SLOT_B"; do
    ( cd "$RB1_OVL/$n" && sha256sum -c --quiet MANIFEST.sha256 ) || die "installed $n fails its manifest"
  done
  say "installed $SLOT_A and $SLOT_B"

  for spec in "${UNITS_A[@]}"; do
    IFS=: read -r unit port _ <<<"$spec"; write_dropin "$unit" "$SLOT_A" "$port"
  done
  for spec in "${UNITS_B[@]}"; do
    IFS=: read -r unit port _ <<<"$spec"; write_dropin "$unit" "$SLOT_B" "$port"
  done

  "$RB1_SYSTEMCTL" daemon-reload
  restart_sequence apply "$SLOT_A" "$SLOT_B"

  # The setting must still be absent: R-B1 makes the key readable, it does not use it.
  # Nothing declared means nothing logged, so any line here is a defect.
  local seen
  seen=$("$RB1_JOURNALCTL" -u turnstone-server -u turnstone-node@2 -u turnstone-node@3 \
            -u turnstone-node@4 -u turnstone-node@5 --since "-15min" --no-pager 2>/dev/null \
            | grep -c 'sdk_retry_suppressed' || true)
  [ "${seen:-0}" = 0 ] || die "the setting is already in force ($seen log lines); expected absent"

  write_phase "$TXN_DIR" applied
  TXN_ARMED=0
  say "R-B1 complete. The setting is still absent; R-B3 is a separate, later step."
  say "state: $TXN_DIR"
}

verb_rollback() {
  want_root
  local dir; dir=$(resolve_state "${RB1_ROLLBACK_STATE:-}")
  say "rolling back transaction $dir"
  rollback_transaction "$dir"
}

VERB=${1:---check}
shift || true
RB1_ROLLBACK_STATE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --state) RB1_ROLLBACK_STATE=${2:-}; shift 2 ;;
    *) die "usage: $0 --check|--apply|--rollback [--state DIR]|--status" ;;
  esac
done

case "$VERB" in
  --check)    verb_check ;;
  --apply)    verb_apply ;;
  --rollback) verb_rollback ;;
  --status)   verb_status ;;
  *)          die "usage: $0 --check|--apply|--rollback [--state DIR]|--status" ;;
esac
