#!/usr/bin/env bash
# Stop the Pi dashboard.
cd "$(dirname "$0")" || exit 1
PIDFILE=.pi_dashboard.pid
if [ -f "$PIDFILE" ]; then
  PID=$(cat "$PIDFILE")
  kill "$PID" 2>/dev/null
  for _ in 1 2 3 4 5; do kill -0 "$PID" 2>/dev/null || break; sleep 0.3; done
  kill -9 "$PID" 2>/dev/null
  rm -f "$PIDFILE"
fi
pkill -f "[p]i_dashboard\.py" 2>/dev/null
sleep 0.3
if pgrep -f "[p]i_dashboard\.py" > /dev/null; then echo "Still running"; exit 1; else echo "Stopped."; fi
