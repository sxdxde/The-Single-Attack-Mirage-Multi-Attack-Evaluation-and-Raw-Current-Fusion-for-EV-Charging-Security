"""
pi_receiver.py -- Test D receiver on the Raspberry Pi.

Receives one message per step over TCP, runs the edge detector on what it receives, echoes the
result (for the round trip time measured on the Mac), and logs flags with receive timestamps.

The receiver loads ONLY model_fnn_s42.npz. It never opens test_data.npz, so it has no access to
the ground truth (which steps were altered). The run_id in the hello message is an opaque label.
One connection = one stream; the detector state is reset per connection.

  python3 pi_receiver.py [port]
"""
import json
import os
import socket
import sys
import time

from pi_detector import EdgeDetector
from pi_monitor import Sampler, summarize
from proto import HELLO, MSG, REPLY, MAGIC, END_SEQ, recv_exact
from pi_status import Publisher

import numpy as np

OUT = "results/pi/testD"
os.makedirs(OUT, exist_ok=True)


def serve(port):
    det = EdgeDetector("model_fnn_s42.npz")
    pub = Publisher(os.environ.get("PI_DASH") == "1")      # off unless PI_DASH=1
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(1)
    print(f"receiver listening on :{port}", flush=True)
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            magic, run_id, n_steps = HELLO.unpack(recv_exact(conn, HELLO.size))
            assert magic == MAGIC
            det.reset()
            samp = Sampler(period=5.0).start()
            log, x = [], np.zeros(14)
            t_start = time.time()
            while True:
                raw = recv_exact(conn, MSG.size)
                t_recv = time.time_ns()                       # receive timestamp (Pi wall clock)
                vals = MSG.unpack(raw)
                seq, send_ts = vals[0], vals[1]
                if seq == END_SEQ:
                    conn.sendall(REPLY.pack(END_SEQ, send_ts, t_recv, 0.0, 0.0, 0))
                    break
                x[:] = vals[2:16]
                y = vals[16]
                yhat, eoe, spike, flag = det.step(x, y)
                conn.sendall(REPLY.pack(seq, send_ts, t_recv, eoe, yhat, 1 if flag else 0))
                log.append((seq, t_recv, y, yhat, eoe, int(spike), int(flag)))
                if pub:
                    pub.send(step=seq, eoe=eoe, flag=int(flag), ub=det.ub, onset=None, rate=None, n=n_steps, label=f"live link run {run_id}")
            mon = samp.stop()
            sm = summarize(mon)
            with open(f"{OUT}/run{run_id:02d}_pi.csv", "w") as f:
                f.write("seq,recv_wall_ns,y_received,yhat,eoe,spike,flag\n")
                for r in log:
                    f.write(f"{r[0]},{r[1]},{r[2]!r},{r[3]!r},{r[4]!r},{r[5]},{r[6]}\n")
            json.dump(dict(run_id=run_id, n_expected=n_steps, n_received=len(log), duration_s=time.time() - t_start,
                           monitor=sm, peer=addr[0]), open(f"{OUT}/run{run_id:02d}_pi.json", "w"), indent=1)
            print(f"run {run_id}: {len(log)}/{n_steps} msgs, flags={sum(r[6] for r in log)}, "
                  f"throttled_ok={sm['throttled_ok']} Tmax={sm['temp_c_max']}", flush=True)
        except Exception as e:
            print(f"run aborted: {e!r}", flush=True)
        finally:
            conn.close()


if __name__ == "__main__":
    serve(int(sys.argv[1]) if len(sys.argv) > 1 else 9002)
