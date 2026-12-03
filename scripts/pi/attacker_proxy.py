"""
attacker_proxy.py -- man in the middle between evse_sender.py and the Pi receiver (Test D).

For ONE chosen halt window (attack seed 42+k, the same generator as Table III:
inject_single_halt_attack_proportional) it sets the reported value y to 0.0 on its way to the Pi.
It writes a ground truth log (which steps were altered) that the Pi never sees, and it
forwards the Pi's echo replies back to the sender. It also streams events to the live dashboard
(dashboard_server.py) over UDP on localhost.

  python3 attacker_proxy.py --run-id 0 --seed 42 --pi 192.168.2.49:9002 --gt-log results/pi/testD/run00_truth.csv
"""
import argparse
import json
import socket
import threading
import time

import numpy as np

from proto import HELLO, MSG, REPLY, MAGIC, END_SEQ, recv_exact


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--listen-port", type=int, default=9001)
    ap.add_argument("--pi", default="192.168.2.49:9002")
    ap.add_argument("--data", default="results/pi/export/test_data.npz")
    ap.add_argument("--gt-log", required=True)
    ap.add_argument("--dash", default="127.0.0.1:9100")
    ap.add_argument("--rate", type=float, default=20.0)
    ap.add_argument("--ub", type=float, default=None)
    ap.add_argument("--start", type=int, default=0, help="window start (stream index of seq 0)")
    ap.add_argument("--limit", type=int, default=0, help="window length")
    a = ap.parse_args()

    d = np.load(a.data)
    k = a.seed - 42
    assert int(d["seeds"][k]) == a.seed
    full_mask = d["halt_mask"][k].astype(bool)       # ground truth window (proxy only)
    n = a.limit if a.limit else len(full_mask) - a.start
    mask = full_mask[a.start:a.start + n]
    onset = max(0, int(d["attack_start"][k]) - a.start)           # relative to the window (seq 0 = stream index --start)
    end = min(n, int(d["attack_end"][k]) - a.start)
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dash = (a.dash.split(":")[0], int(a.dash.split(":")[1]))

    def emit(ev):
        try:
            udp.sendto(json.dumps(ev).encode(), dash)
        except Exception:
            pass

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", a.listen_port))
    srv.listen(1)
    snd, _ = srv.accept()
    snd.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    host, port = a.pi.split(":")
    pi = socket.create_connection((host, int(port)))
    pi.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    hello = recv_exact(snd, HELLO.size)
    pi.sendall(hello)
    emit(dict(t="run_start", pos=k, seed=a.seed, run_id=a.run_id, n=n, onset=onset, end=end, rate=a.rate, ub=a.ub))

    fwd_t = {}                      # seq -> (perf_ns at forward, altered, y_orig, y_fwd)
    lock = threading.Lock()

    def down():
        try:
            while True:
                raw = recv_exact(pi, REPLY.size)
                t = time.perf_counter_ns()
                seq, ts, pw, eoe, yhat, flag = REPLY.unpack(raw)
                snd.sendall(raw)
                if seq == END_SEQ:
                    break
                with lock:
                    tf, alt, yo, yf = fwd_t.get(seq, (t, 0, 0.0, 0.0))
                emit(dict(t="step", pos=k, seq=seq, y=yf, y_orig=yo, altered=alt, eoe=eoe, yhat=yhat, flag=flag,
                          link_rtt_ms=(t - tf) / 1e6))
        except Exception as e:
            print("proxy down ended:", repr(e))

    th = threading.Thread(target=down, daemon=True)
    th.start()
    rows = []
    try:
        while True:
            raw = recv_exact(snd, MSG.size)
            vals = list(MSG.unpack(raw))
            seq = vals[0]
            if seq == END_SEQ:
                pi.sendall(raw)
                break
            y_orig = vals[16]
            alt = bool(mask[seq])
            if alt:
                vals[16] = 0.0                              # the tampering: reported value set to zero
            t = time.perf_counter_ns()
            with lock:
                fwd_t[seq] = (t, int(alt), y_orig, vals[16])
            pi.sendall(MSG.pack(*vals))
            rows.append((seq, int(alt), int(alt and y_orig != 0.0), y_orig, vals[16], t, time.time_ns(), seq + a.start))
    finally:
        th.join(timeout=10)
        with open(a.gt_log, "w") as f:
            f.write("seq,altered_in_window,value_changed,y_orig,y_forwarded,proxy_fwd_mono_ns,proxy_fwd_wall_ns,abs_idx\n")
            for r in rows:
                f.write(f"{r[0]},{r[1]},{r[2]},{r[3]!r},{r[4]!r},{r[5]},{r[6]},{r[7]}\n")
        emit(dict(t="run_end", pos=k))
        snd.close(); pi.close(); srv.close()
        print(f"proxy run {a.run_id} seed {a.seed}: halt rel [{onset},{end}) altered={int(mask.sum())} "
              f"value_changed={sum(r[2] for r in rows)}")


if __name__ == "__main__":
    main()
