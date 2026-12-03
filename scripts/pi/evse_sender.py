"""
evse_sender.py -- Mac side "charger": streams the recorded clean stream, one message per step.

Each message carries a sequence number and a send timestamp (sender monotonic clock). The Pi echoes
the timestamp back, so latency is a ROUND TRIP TIME measured on this one clock (the Mac and Pi clocks
are not compared). The path is sender -> attacker_proxy -> Pi and back.
The sender sends the clean y; it does not know which steps the proxy alters.

  python3 evse_sender.py --run-id 0 --port 9001 --rate 20 --out results/pi/testD/run00_sender.csv
"""
import argparse
import socket
import threading
import time

import numpy as np

from proto import HELLO, MSG, REPLY, MAGIC, END_SEQ, recv_exact


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", type=int, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9001)
    ap.add_argument("--rate", type=float, default=20.0)
    ap.add_argument("--data", default="results/pi/export/test_data.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0, help="first stream index to send (window start)")
    ap.add_argument("--limit", type=int, default=0, help="send only N steps from --start (window length)")
    a = ap.parse_args()

    d = np.load(a.data)
    X, y = d["X"].astype(np.float64), d["y_true"]
    n = a.limit if a.limit else len(y) - a.start
    X, y = X[a.start:a.start + n], y[a.start:a.start + n]
    s = socket.create_connection((a.host, a.port))
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s.sendall(HELLO.pack(MAGIC, a.run_id, n))

    send_t = np.zeros(n, dtype=np.int64)      # perf_counter_ns at send
    send_wall = np.zeros(n, dtype=np.int64)
    rec = {}                                  # seq -> (t_recv_ns, flag, eoe, pi_recv_wall_ns)
    order_viol = [0]
    done = threading.Event()

    def reader():
        last = -1
        try:
            while True:
                seq, ts, pi_wall, eoe, yhat, flag = REPLY.unpack(recv_exact(s, REPLY.size))
                t = time.perf_counter_ns()
                if seq == END_SEQ:
                    break
                if seq <= last:
                    order_viol[0] += 1
                last = max(last, seq)
                rec[seq] = (t, flag, eoe, pi_wall)
        except Exception as e:
            print("sender reader ended:", repr(e))
        finally:
            done.set()

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    perf = time.perf_counter
    t0 = perf()
    for i in range(n):
        slack = t0 + i / a.rate - perf()
        if slack > 0:
            time.sleep(slack)
        send_t[i] = time.perf_counter_ns()
        send_wall[i] = time.time_ns()
        s.sendall(MSG.pack(i, int(send_t[i]), *X[i], y[i]))
    time.sleep(0.5)
    s.sendall(MSG.pack(END_SEQ, 0, *([0.0] * 15)))
    done.wait(timeout=10)
    s.close()

    with open(a.out, "w") as f:
        f.write("seq,send_wall_ns,send_mono_ns,recv_mono_ns,rtt_ms,flag,eoe,pi_recv_wall_ns\n")
        for i in range(n):
            if i in rec:
                t, fl, eoe, pw = rec[i]
                f.write(f"{i},{send_wall[i]},{send_t[i]},{t},{(t - send_t[i]) / 1e6:.4f},{fl},{eoe!r},{pw}\n")
            else:
                f.write(f"{i},{send_wall[i]},{send_t[i]},,,,,\n")
    print(f"sender run {a.run_id}: sent {n}, echoes {len(rec)}, lost {n - len(rec)}, out-of-order {order_viol[0]}")


if __name__ == "__main__":
    main()
