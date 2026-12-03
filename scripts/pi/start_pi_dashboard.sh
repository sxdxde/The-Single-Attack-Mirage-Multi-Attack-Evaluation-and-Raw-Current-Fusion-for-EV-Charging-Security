#!/usr/bin/env bash
# Start the Pi dashboard (standard library only) on port 8080. Refuses to start while Test B or E is running.
cd "$(dirname "$0")" || exit 1
PIDFILE=.pi_dashboard.pid
PORT="${1:-8080}"
if pgrep -f "[p]i_tests\.py B|[p]i_testE\.py" > /dev/null; then
  echo "Refusing to start: a timing test (B or E) is running."; exit 1
fi
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "Already running (pid $(cat "$PIDFILE"))."
else
  setsid nohup python3 pi_dashboard.py --port "$PORT" > pi_dashboard.log 2>&1 < /dev/null &
  echo $! > "$PIDFILE"
  sleep 1
  if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then echo "Failed to start, see pi_dashboard.log"; cat pi_dashboard.log; rm -f "$PIDFILE"; exit 1; fi
  echo "Started (pid $(cat "$PIDFILE"))."
fi
IP=$(hostname -I | awk '{print $1}')
echo "Pi browser:  http://localhost:$PORT"
echo "From the Mac: http://$IP:$PORT"
