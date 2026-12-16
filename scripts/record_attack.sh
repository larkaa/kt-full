#!/usr/bin/env bash
# Attack training data (needs Input Monitoring and typing).
#
#   bash scripts/record_attack.sh                               # default: 4 lap + 2 desk + 1 towel
#   KT_TYPIST=t2 KT_DESK=3 KT_LAP=0 KT_TOWEL=0 bash scripts/record_attack.sh   # another typist (with consent)
#   KT_LINES=12 KT_PROSE_LINES=6 KT_SUDO=1 ...                  # lines per session, read the sensor through sudo
#   KT_ONLY_LAP=1 KT_LAP=3 bash scripts/record_attack.sh  # lap sessions only (no desk, no towel)
#   KT_GYRO=0 ...                                               # accelerometer only (default records gyro too)
#   KT_CORPUS=v1 KT_PROSE_LINES=0 ...                           # the old all-prose sessions
#
# Each session is SHORT (~3-4 min) and has two blocks:
#   1. KT_LINES lines of corpus v2: real words picked so rare keys (q x j z k . ,) are as common
#      as the vowels. This is what trains the per-key model; it moves balanced accuracy per minute
#      far more than prose, whose minutes go mostly to space/e/t that are already learned.
#   2. KT_PROSE_LINES lines of natural prose (v1): word accuracy / CER are scored on these only.
# Each run continues where the last one stopped in v2, so sessions do not repeat text.
# Vary posture / time of day between sessions: many short varied sessions beat few long ones.
# Other typists only with their consent; use an ID (t2, t3...), never a name. Ends with eval,
# the and reports/attack.md.
set -euo pipefail

cd "$(dirname "$0")/.."
REPO=$(pwd)
KT="$REPO/.venv/bin/keytremor"
PY="$REPO/.venv/bin/python"
TYPIST=${KT_TYPIST:-me}
DESK=${KT_DESK:-2}
TOWEL=${KT_TOWEL:-1}
if [[ "${KT_ONLY_LAP:-0}" == "1" ]]; then DESK=0; TOWEL=0; fi
LAP=${KT_LAP:-4}
CORPUS=${KT_CORPUS:-v2}
LINES=${KT_LINES:-12}
PROSE=${KT_PROSE_LINES:-6}
SUDO_FLAG=()
if [[ "${KT_SUDO:-0}" == "1" ]]; then SUDO_FLAG=(--sudo); fi
GYRO_FLAG=()
if [[ "${KT_GYRO:-1}" == "0" ]]; then GYRO_FLAG=(--no-gyro); fi

step() { printf '\n=== %s ===\n' "$*"; }
pause() {
  read -r -p "$* Press Enter to continue. " _
  if [[ ${#SUDO_FLAG[@]} -gt 0 ]]; then sudo -v; fi
}
cleanup() {
  local p
  for p in $(jobs -p); do kill "$p" 2>/dev/null || true; done
}
trap cleanup EXIT INT TERM

step "build + probe"
make venv helpers
if ! bin/kt-keytap --probe; then
  echo "Grant Input Monitoring to this terminal (System Settings > Privacy & Security), restart it, rerun."
  exit 3
fi

# Where to start: sessions of this typist already recorded on $CORPUS (each run moves on).
n=$("$PY" -c "import sys; from keytremor import dataset; print(len(dataset.find_sessions(typist=sys.argv[1], corpus=sys.argv[2])))" "$TYPIST" "$CORPUS")
total=$("$PY" -c "from keytremor import corpus; print(len(corpus.prompts(corpus.load('$CORPUS'))))")
prose_total=$("$PY" -c "from keytremor import corpus; print(len(corpus.prompts(corpus.load('v1'))))")

record() {  # surface, index
  local surface=$1 i=$2
  local first=$(( (n * LINES) % (total - LINES + 1) ))
  local pfirst=$(( (n * PROSE) % (prose_total - PROSE + 1) ))
  n=$((n + 1))
  step "$surface session $i: $LINES $CORPUS lines from line $first, then $PROSE prose lines. Ctrl-C ends early (kept)."
  pause "Laptop on the $surface. Change posture a little from the last session. Take a break first if you need one."
  "$KT" record --typist "$TYPIST" --surface "$surface" --session "atk-$(date +%Y%m%d-%H%M%S)-$surface" \
    --corpus "$CORPUS" --first-line "$first" --lines "$LINES" \
    --prose-lines "$PROSE" --prose-first "$pfirst" --note attack \
    ${SUDO_FLAG[@]+"${SUDO_FLAG[@]}"} ${GYRO_FLAG[@]+"${GYRO_FLAG[@]}"} || true
}

for i in $(seq 1 "$LAP"); do record lap "$i/$LAP"; done
for i in $(seq 1 "$TOWEL"); do record towel "$i/$TOWEL"; done
for i in $(seq 1 "$DESK"); do record desk "$i/$DESK"; done

step "eval (kNN + CNN, nested selection, learning curve), report"
"$KT" eval
"$PY" scripts/report_attack.py
echo "Done: reports/attack.md. Raw data stays in data/ (gitignored)."
