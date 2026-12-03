#!/usr/bin/env bash
# Photo run for the paper: replay seed 49 (first 200 steps of the stream) at 0.6 steps/s (333 s, 180x compression)
# through the plain FNN and then Fusion-FNN, shown on the Pi dashboard (:8080) and the Mac dashboard (:8765).
# get_throttled is logged before and after each run; a run with anything but 0x0 must be repeated.
cd "$(dirname "$0")" || exit 1
RATE="${RATE:-0.6}"; MAC="${MAC:-192.168.2.1}"; LEAD="${LEAD:-45}"; HOLD="${HOLD:-150}"
mkdir -p results/pi/demo5; LOG=results/pi/demo5/sequence.log
thr() { echo "$(date +%T) $1: get_throttled=$(vcgencmd get_throttled | cut -d= -f2) temp=$(vcgencmd measure_temp | cut -d= -f2)" >> "$LOG"; }
echo "$(date +%T) start, lead-in ${LEAD}s, rate ${RATE} steps/s" > "$LOG"
sleep "$LEAD"
thr "before plain FNN"
python3 pi_replay.py --stream attack:7 --first 200 --rate "$RATE" --status --mac "$MAC" --out results/pi/demo5/fnn_seed49.csv >> "$LOG" 2>&1
thr "after plain FNN"
echo "$(date +%T) holding the final frame ${HOLD}s" >> "$LOG"; sleep "$HOLD"
thr "before Fusion-FNN"
python3 pi_replay_fusion.py --seed 49 --first 200 --rate "$RATE" --status --mac "$MAC" --out results/pi/demo5/fusion_seed49.csv >> "$LOG" 2>&1
thr "after Fusion-FNN"
echo "$(date +%T) done" >> "$LOG"
