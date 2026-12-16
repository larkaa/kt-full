#!/usr/bin/env bash
# Defense bench data (needs Input Monitoring, the Microphone permission and typing).
# Several hours in total; run it in steps over several days if needed.
#
#   bash scripts/record_defense.sh                      # every step, typist "me"
#   KT_STEPS="modes" KT_MODES="decoy sync" bash scripts/record_defense.sh   # only some steps/modes
#   KT_PER=3 KT_LINES=15 KT_SUDO=0 ...                        # sessions per role/surface, lines each
#
# Steps (KT_STEPS, in this order):
#   clean    shield-off sessions on desk, lap and a folded towel under the laptop, up to KT_PER each
#            (sessions you already recorded, e.g. with record_attack.sh, count)
#   modes    per shield mode: KT_PER train + KT_PER test sessions on the desk, then your 1–5 annoyance rating
#   latency  sync timing: motor pulses at rest, then the last sync session
#   costs    loudness / CPU / battery / duty per mode, 60 s each: QUIET ROOM, CHARGER UNPLUGGED, don't type
#   report   keytremor eval --defense + reports/defense.md
set -euo pipefail

cd "$(dirname "$0")/.."
REPO=$(pwd)
KT="$REPO/.venv/bin/keytremor"
PY="$REPO/.venv/bin/python"
TYPIST=${KT_TYPIST:-me}
PER=${KT_PER:-3}
LINES=${KT_LINES:-15}
MODES=${KT_MODES:-"noise burst decoy sync"}
STEPS=${KT_STEPS:-"clean modes latency costs report"}
HALF=24
SUDO_FLAG=()
if [[ "${KT_SUDO:-0}" == "1" ]]; then SUDO_FLAG=(--sudo); fi

step() { printf '\n=== %s ===\n' "$*"; }
pause() {
  read -r -p "$* Press Enter to continue. " _
  if [[ ${#SUDO_FLAG[@]} -gt 0 ]]; then sudo -v; fi
}
cleanup() {
  local p
  for p in $(jobs -p); do kill "$p" 2>/dev/null || true; done
  "$KT" stop >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM
has() { [[ " $STEPS " == *" $1 "* ]]; }

count() {  # shield, surface, [note] → number of usable typing sessions already recorded
  "$PY" - "$TYPIST" "$1" "$2" "${3:-}" <<'EOF'
import sys
from keytremor import train
typist, shield, surface, note = sys.argv[1:5]
s = train.typing_sessions(typist=typist, shield=shield, surface=surface)
print(sum(1 for x in s if note in str(x.meta.get("note", ""))))
EOF
}

n=0
record() {  # surface, shield, note, label → records one session, sets LAST
  local surface=$1 shield=$2 note=$3 label=$4 first=$(( (n % 2) * HALF ))
  n=$((n + 1))
  LAST="def-$(date +%Y%m%d-%H%M%S)-$shield-$surface"
  step "$label: $LINES lines from line $first. Ctrl-C ends early (the session is kept)."
  pause "Laptop on the $surface, normal posture and speed. Shield: $shield."
  "$KT" record --typist "$TYPIST" --surface "$surface" --shield "$shield" --session "$LAST" \
    --first-line "$first" --lines "$LINES" --note "$note" "${SUDO_FLAG[@]}" || true
}

rating() {  # mode
  local r=""
  while [[ ! "$r" =~ ^[1-5]$ ]]; do
    read -r -p "How annoying was '$1' while typing? 1 (barely noticed) to 5 (unbearable): " r
  done
  "$KT" costs --mode "$1" --annoyance "$r" --rating-only
}

step "build + probe"
make venv helpers
if ! bin/kt-keytap --probe; then
  echo "Grant Input Monitoring to this terminal (System Settings > Privacy & Security), restart it, rerun."
  exit 3
fi
mkdir -p results

if has clean; then
  for surface in desk lap towel; do
    have=$(count none "$surface")
    for ((i = have + 1; i <= PER; i++)); do
      [[ $surface == towel ]] && echo "Fold a towel and put it under the laptop (lap or desk under it, your choice; keep it the same)."
      record "$surface" none "defense-clean" "clean $surface session $i/$PER"
    done
  done
fi

if has modes; then
  for mode in $MODES; do
    for role in train test; do
      have=$(count "$mode" desk "defense-$role")
      for ((i = have + 1; i <= PER; i++)); do
        record desk "$mode" "defense-$role" "$mode ($role) session $i/$PER"
      done
    done
    rating "$mode"
  done
fi

if has latency; then
  step "sync latency: motor pulses at rest (keep your hands off the laptop)"
  pause "Hands off."
  "$KT" shield --latency-probe --out results/shield_latency.json || echo "probe failed (kt-imu without sudo?); continuing"
  last=$(find "data/v1/$TYPIST" -maxdepth 1 -name "def-*-sync-desk" 2>/dev/null | sort | tail -1 || true)
  if [[ -n "$last" ]]; then
    "$KT" shield --latency "$last" --out results/shield_latency.json
  else
    echo "no sync session yet: rerun with KT_STEPS=latency after the modes step"
  fi
fi

if has costs; then
  step "costs: 10 s room floor + 60 s per mode, no typing"
  pmset -g batt
  pause "Quiet room, charger UNPLUGGED, hands off the keyboard. Allow the microphone if macOS asks."
  for mode in off $MODES; do
    step "costs: $mode"
    "$KT" costs --mode "$mode" --seconds 60
  done
fi

if has report; then
  step "defense eval (naive / adaptive / filtering, physical) and report"
  "$KT" eval --defense
  "$PY" scripts/report_defense.py
  echo "Done: reports/defense.md. Raw data stays in data/ (gitignored)."
fi
