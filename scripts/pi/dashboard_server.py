"""
dashboard_server.py -- live dashboard for Test D, a local web page on the Mac.

  python3 dashboard_server.py            then open http://127.0.0.1:8765

It listens for UDP events from attacker_proxy.py and from the Pi replays (pi_replay.py / pi_replay_fusion.py --status --mac) on UDP :9100 and serves the page with
Server-Sent Events. The page shows the EoE trace, the attacked window (ground truth from the proxy),
the Pi's alarm status and the detection delay. No external libraries are loaded.
"""
import json
import queue
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = dict(runs={}, current=None, results={}, ub=None, health=[])
HEALTH_CSV = [None]
SUBS, LOCK = [], threading.Lock()


def handle(ev):
    t = ev["t"]
    key = f"{ev.get('model', '')}{ev['pos']}" if "pos" in ev else None      # results are keyed per model and position
    with LOCK:
        if t == "run_start":
            ev["ub"] = ev.get("ub") or STATE["ub"]
            STATE["current"] = key
            STATE["runs"][key] = dict(meta=ev, steps=0)
        elif t == "step":
            r = STATE["runs"].get(key)
            if r:
                r["steps"] = ev["seq"] + 1
                m = r["meta"]
                if ev["flag"] and "first_flag" not in r and ev["seq"] >= m["onset"]:
                    r["first_flag"] = ev["seq"]
                    ds = ev["seq"] - m["onset"]
                    STATE["results"][key] = dict(seed=m["seed"], model=m.get("model", ""), onset=m["onset"], first_flag=ev["seq"],
                                                 delay_steps=ds, delay_s=ds / m["rate"])
        elif t == "run_end":
            r = STATE["runs"].get(key)
            if r and key not in STATE["results"]:
                STATE["results"][key] = dict(seed=r["meta"]["seed"], model=r["meta"].get("model", ""), onset=r["meta"]["onset"],
                                             first_flag=None, delay_steps=None, delay_s=None)
        for q in list(SUBS):
            q.put(ev)


def health_loop(port):
    """UDP health samples from pi_health.py on the Pi (port 9101); also written to a CSV for the paper figure."""
    import csv, time
    os.makedirs(os.path.join(HERE, "..", "..", "results", "pi", "health"), exist_ok=True)
    path = os.path.join(HERE, "..", "..", "results", "pi", "health", time.strftime("pi_health_%Y%m%d_%H%M%S.csv"))
    f = open(path, "w", newline="")
    w = csv.writer(f)
    w.writerow(["mac_wall", "pi_wall", "seq", "temp_c", "throttled", "arm_mhz", "load_cpu0", "load_cpu1", "load_cpu2",
                "load_cpu3", "ram_used_mb"])
    print("health CSV:", os.path.abspath(path))
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("0.0.0.0", port))
    while True:
        data, _ = s.recvfrom(65535)
        try:
            ev = json.loads(data)
            ev["mac_wall"] = time.time()
            w.writerow([ev["mac_wall"], ev["pi_wall"], ev["seq"], ev["temp_c"], ev["throttled"], ev["arm_mhz"],
                        *ev["load"], ev["ram_used_mb"]])
            f.flush()
            with LOCK:
                STATE["health"] = (STATE["health"] + [ev])[-400:]
                for q in list(SUBS):
                    q.put(ev)
        except Exception as e:
            print("bad health event", e)


def udp_loop(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("0.0.0.0", port))
    while True:
        data, _ = s.recvfrom(65535)
        try:
            handle(json.loads(data))
        except Exception as e:
            print("bad event", e)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = open(os.path.join(HERE, "dashboard.html"), "rb").read()
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        elif self.path == "/state":
            with LOCK:
                body = json.dumps(dict(results=STATE["results"], current=STATE["current"])).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
        elif self.path == "/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            q = queue.Queue()
            with LOCK:
                SUBS.append(q)
                snap = json.dumps(dict(t="snapshot", results=STATE["results"], current=STATE["current"], health=STATE["health"]))
            try:
                self.wfile.write(f"data: {snap}\n\n".encode()); self.wfile.flush()
                while True:
                    try:
                        ev = q.get(timeout=15)
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
            except Exception:
                pass
            finally:
                with LOCK:
                    if q in SUBS:
                        SUBS.remove(q)
        else:
            self.send_response(404); self.end_headers()


if __name__ == "__main__":
    import numpy as np
    try:
        STATE["ub"] = float(np.load(os.path.join(HERE, "..", "..", "results", "pi", "export", "model_fnn_s42.npz"))["iqr_ub"])
    except Exception:
        pass
    threading.Thread(target=udp_loop, args=(9100,), daemon=True).start()
    threading.Thread(target=health_loop, args=(9101,), daemon=True).start()
    print("dashboard on http://127.0.0.1:8765")
    ThreadingHTTPServer(("127.0.0.1", 8765), H).serve_forever()
