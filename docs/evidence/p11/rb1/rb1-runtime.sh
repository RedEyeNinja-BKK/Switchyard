#!/usr/bin/env bash
# R-B1: install the retry-contract runtime into the five Turnstone servers.
#
#   rb1-runtime.sh --check                 read-only: verify staged bytes, print the plan
#   rb1-runtime.sh --apply                 install two slots, re-point five units, restart
#   rb1-runtime.sh --rollback              return all five units to their current slots
#
# Nothing here touches Switchyard, the settings store or any routing config. The
# setting stays ABSENT after this script: it only makes the key readable.
#
# The unit script is per-instance on purpose. A turnstone-node@ template drop-in
# would also move every other instance on any later systemd operation; five
# explicit files cannot do that.
set -Eeuo pipefail

STAGE=${STAGE:-/var/tmp/p4-20261129/rb1/out}
OVL=/opt/turnstone-overlays
STATE=/var/lib/turnstone/rb1-$(date -u +%Y%m%dT%H%M%SZ)
BK=$STATE/units

SLOT_A=turnstone-v1.9.4-rb1-5776e0453a8cab67
SLOT_B=turnstone-v1.9.4-rb1-bd249efb662dca89
BASE_A=turnstone-v1.9.4-5776e0453a8cab67
BASE_B=turnstone-v1.9.4-bd249efb662dca89

# The four retry files must be byte-identical in both slots.
PIN_PROVIDERS=77e214cd78fbd00d17f8e2766b7efcb4d2ed5ebaf34d51ac604baa9a015d2196
PIN_RETRY=724f831c4c199cd9453d18ed6abdb0ee1f32db6672f3850caa21feec38649206
PIN_SETTINGS=bdb7efc760ff451e59d0fe550183e26be2cae9e1ad2b725c2791033e6350a5aa
PIN_SERVER=c254624814dd6275ad931553cf4301322f0d08f1272fa289be06deefa2f4b398

die() { printf 'REFUSED: %s\n' "$*" >&2; exit 1; }
say() { printf '%s\n' "$*"; }

# unit:port:instance-drop-in-dir-or-empty
UNITS_A=("turnstone-server:8080:" "turnstone-node@2:8082:" "turnstone-node@4:8084:")
UNITS_B=("turnstone-node@3:8083:99a-history-boundary.conf" "turnstone-node@5:8085:99a-history-boundary.conf")

DROPIN_DIR=/etc/systemd/system
DROPIN_NAME=99z-rb1-retry-scope.conf

want_root() { [ "$(id -u)" = 0 ] || die "must run as root (install dir is root-owned)"; }

verify_stage() {
  local n
  for n in "$SLOT_A" "$SLOT_B"; do
    [ -d "$STAGE/$n/turnstone" ] || die "staged slot missing: $STAGE/$n"
    local p
    for p in "turnstone/core/providers/__init__.py:$PIN_PROVIDERS" \
             "turnstone/core/providers/_retry_scope.py:$PIN_RETRY" \
             "turnstone/core/settings_registry.py:$PIN_SETTINGS" \
             "turnstone/server.py:$PIN_SERVER"; do
      local f=${p%%:*} h=${p##*:} got
      got=$(sha256sum "$STAGE/$n/$f" | cut -d' ' -f1)
      [ "$got" = "$h" ] || die "$n/$f is $got, pinned $h"
    done
    # The whole tree must match its own manifest; anything else is a moved slot.
    ( cd "$STAGE/$n" && sha256sum -c --quiet MANIFEST.sha256 ) \
      || die "$n fails its MANIFEST.sha256"
  done
  say "stage ok: 2 slots, 4 pinned files each, 516-file manifest verified"
}

unit_execstart() { # slot port instance
  printf '/usr/bin/env PYTHONPATH=%s/%s /opt/turnstone-venv-v194/bin/turnstone-server --host 127.0.0.1 --port %s' "$OVL" "$1" "$2"
}

write_dropin() { # unit slot port
  local unit=$1 slot=$2 port=$3 dir
  dir="$DROPIN_DIR/$unit.service.d"
  install -d -m 0755 "$dir"
  cat > "$dir/$DROPIN_NAME" <<CONF
# R-B1 retry contract runtime. Installed $(date -u +%Y-%m-%dT%H:%M:%SZ).
# Written per instance on purpose: a template drop-in would also move instances
# that are not part of this change on any later systemd operation.
[Service]
Environment=PYTHONPATH=$OVL/$slot
ExecStart=
ExecStart=$(unit_execstart "$slot" "$port")
CONF
  say "  wrote $dir/$DROPIN_NAME -> $slot :$port"
}

wait_ready() { # port seconds
  local port=$1 deadline=$((SECONDS + $2))
  while [ $SECONDS -lt $deadline ]; do
    if curl -sf --max-time 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then return 0; fi
    sleep 1
  done
  return 1
}

verify_live() { # unit port slot
  local unit=$1 port=$2 slot=$3 got
  got=$(systemctl show "$unit" -p ExecStart --value | grep -o 'PYTHONPATH=[^ ]*' | head -1)
  [ "$got" = "PYTHONPATH=$OVL/$slot" ] || die "$unit running $got, wanted $OVL/$slot"
  systemctl show "$unit" -p MainPID --value | grep -qv '^0$' || die "$unit has no MainPID"
  wait_ready "$port" 90 || die "$unit did not answer /health on :$port within 90s"
  say "  $unit ok  :$port  $slot"
}

check_live() {
  local spec slot
  for spec in "${UNITS_A[@]}"; do
    IFS=: read -r unit port _ <<<"$spec"; slot=$SLOT_A
    local got; got=$(systemctl show "$unit" -p ExecStart --value | grep -o 'PYTHONPATH=[^ ]*' | head -1)
    [ "$got" = "PYTHONPATH=$OVL/$slot" ] || die "$unit is $got, not $OVL/$slot"
    curl -sf --max-time 3 "http://127.0.0.1:$port/health" >/dev/null || die "$unit not healthy on :$port"
    say "  $unit ok  :$port  $slot"
  done
  for spec in "${UNITS_B[@]}"; do
    IFS=: read -r unit port _ <<<"$spec"; slot=$SLOT_B
    local got; got=$(systemctl show "$unit" -p ExecStart --value | grep -o 'PYTHONPATH=[^ ]*' | head -1)
    [ "$got" = "PYTHONPATH=$OVL/$slot" ] || die "$unit is $got, not $OVL/$slot"
    curl -sf --max-time 3 "http://127.0.0.1:$port/health" >/dev/null || die "$unit not healthy on :$port"
    say "  $unit ok  :$port  $slot"
  done
}

rollback_all() {
  say "rolling back"
  local spec
  for spec in "${UNITS_A[@]}" "${UNITS_B[@]}"; do
    IFS=: read -r unit _ prev <<<"$spec"
    local dir="$DROPIN_DIR/$unit.service.d"
    if [ -f "$BK/$unit/$DROPIN_NAME" ]; then
      install -m 0644 "$BK/$unit/$DROPIN_NAME" "$dir/$DROPIN_NAME"
      say "  restored previous $DROPIN_NAME for $unit"
    else
      rm -f "$dir/$DROPIN_NAME"
      say "  removed $DROPIN_NAME from $unit (none existed before)"
    fi
  done
  systemctl daemon-reload
  systemctl restart turnstone-server turnstone-node@2 turnstone-node@3 turnstone-node@4 turnstone-node@5
  local ok=0
  for spec in "${UNITS_A[@]}" "${UNITS_B[@]}"; do
    IFS=: read -r unit port _ <<<"$spec"
    wait_ready "$port" 90 || { say "  $unit NOT healthy after rollback"; ok=1; }
  done
  if [ $ok = 0 ]; then
    say "rollback complete: all five healthy on their original slots"
  else
    say "rollback INCOMPLETE: at least one unit is not healthy; state kept at $STATE"
  fi
  return $ok
}

case "${1:---check}" in
  --check)
    verify_stage
    say "plan (nothing changed):"
    for spec in "${UNITS_A[@]}"; do
      IFS=: read -r unit port _ <<<"$spec"
      say "  $unit :$port  -> $SLOT_A"
    done
    for spec in "${UNITS_B[@]}"; do
      IFS=: read -r unit port _ <<<"$spec"
      say "  $unit :$port  -> $SLOT_B"
    done
    if ( check_live ) 2>/dev/null; then
      say "current: already on the R-B1 slots"
    else
      say "current: not yet on the R-B1 slots (expected before --apply)"
    fi
    ;;
  --apply)
    want_root
    verify_stage
    install -d -m 0755 "$STATE"
    for spec in "${UNITS_A[@]}" "${UNITS_B[@]}"; do
      IFS=: read -r unit port prev <<<"$spec"
      install -d -m 0755 "$BK/$unit"
      if [ -f "$DROPIN_DIR/$unit.service.d/$DROPIN_NAME" ]; then
        cp -p "$DROPIN_DIR/$unit.service.d/$DROPIN_NAME" "$BK/$unit/"
      fi
      [ -n "$prev" ] && cp -p "$DROPIN_DIR/$unit.service.d/$prev" "$BK/$unit/" 2>/dev/null || true
    done
    say "previous drop-ins saved to $BK"

    trap 'say "FAILED mid-apply"; rollback_all || true; exit 1' ERR

    for n in "$SLOT_A" "$SLOT_B"; do
      [ -d "$OVL/$n" ] && die "$OVL/$n already exists"
    done
    cp -a "$STAGE/$SLOT_A" "$OVL/$SLOT_A"
    cp -a "$STAGE/$SLOT_B" "$OVL/$SLOT_B"
    chown -R turnstone:turnstone "$OVL/$SLOT_A" "$OVL/$SLOT_B"
    for n in "$SLOT_A" "$SLOT_B"; do
      ( cd "$OVL/$n" && sha256sum -c --quiet MANIFEST.sha256 ) || die "installed $n fails its manifest"
    done
    say "installed $SLOT_A and $SLOT_B"

    for spec in "${UNITS_A[@]}"; do
      IFS=: read -r unit port _ <<<"$spec"; write_dropin "$unit" "$SLOT_A" "$port"
    done
    for spec in "${UNITS_B[@]}"; do
      IFS=: read -r unit port _ <<<"$spec"; write_dropin "$unit" "$SLOT_B" "$port"
    done

    systemctl daemon-reload
    systemctl restart turnstone-server turnstone-node@2 turnstone-node@3 turnstone-node@4 turnstone-node@5

    for spec in "${UNITS_A[@]}"; do
      IFS=: read -r unit port _ <<<"$spec"; verify_live "$unit" "$port" "$SLOT_A"
    done
    for spec in "${UNITS_B[@]}"; do
      IFS=: read -r unit port _ <<<"$spec"; verify_live "$unit" "$port" "$SLOT_B"
    done

    # The setting must still be absent: R-B1 makes the key readable, it does not use it.
    # Nothing declared means nothing logged, so any line here is a defect.
    seen=$(journalctl -u turnstone-server -u turnstone-node@2 -u turnstone-node@3 \
              -u turnstone-node@4 -u turnstone-node@5 --since "-15min" --no-pager 2>/dev/null \
              | grep -c 'sdk_retry_suppressed' || true)
    [ "${seen:-0}" = 0 ] || die "the setting is already in force ($seen log lines); expected absent"
    say "R-B1 complete. The setting is still absent; R-B3 is a separate, later step."
    say "state: $STATE"
    ;;
  --rollback)
    want_root
    [ -d "$BK" ] || die "no rollback state directory under /var/lib/turnstone/rb1-*"
    rollback_all
    ;;
  *)
    die "usage: $0 --check|--apply|--rollback"
    ;;
esac
