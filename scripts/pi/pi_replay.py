"""
pi_replay.py -- stream recorded rows through the edge detector and log flags with timestamps.

This is a replay of recorded data, not a live charger. `rate` is steps per second
(0 = as fast as possible). One recorded step is a 5 minute report, so 20 steps/s is a
time compression of 300 s x 20 = 6,000x.

Log columns: step, t_arrive_s (monotonic, seconds from replay start, time the row is released),
t_done_s (monotonic, time the detector finished the step), wall_ns (time.time_ns at done),
y_reported, yhat, eoe, spike, flag.
"""
import argparse
import time

import numpy as np

from pi_detector import EdgeDetector


def replay(det, X, y, rate=0.0, progress=False, status=None, onset=None, step_offset=0, label=None, end=None, y_clean=None, seed=None):
    n = len(y)
    out = dict(t_arrive=np.zeros(n), t_done=np.zeros(n), wall_ns=np.zeros(n, dtype=np.int64),
               yhat=np.zeros(n), eoe=np.zeros(n), spike=np.zeros(n, dtype=np.int8), flag=np.zeros(n, dtype=np.int8))
    det.reset()
    perf = time.perf_counter
    t0 = perf()
    for i in range(n):
        if rate > 0:
            target = t0 + i / rate
            slack = target - perf()
            if slack > 0:
                time.sleep(slack)
        out["t_arrive"][i] = perf() - t0
        yhat, eoe, spike, flag = det.step(X[i], y[i])
        out["t_done"][i] = perf() - t0
        out["wall_ns"][i] = time.time_ns()
        out["yhat"][i], out["eoe"][i], out["spike"][i], out["flag"][i] = yhat, eoe, spike, flag
        if status:          # opt-in feed for pi_dashboard.py; never enabled in Tests A to E
            status.send(step=i, eoe=float(eoe), flag=int(flag), ub=det.ub, onset=onset, end=end, rate=rate or None, n=n, label=label,
                        y=float(y[i]), y_orig=float(y_clean[i]) if y_clean is not None else None, yhat=float(yhat), seed=seed)
        if progress and i % 500 == 0:
            print(f"  step {i}/{n}", flush=True)
    if status:
        status.send(done=True)
    return out


def write_csv(path, out, y, offset=0):
    n = len(y)
    with open(path, "w") as f:
        f.write("step,t_arrive_s,t_done_s,wall_ns,y_reported,yhat,eoe,spike,flag\n")
        for i in range(n):
            f.write(f"{i + offset},{out['t_arrive'][i]:.6f},{out['t_done'][i]:.6f},{out['wall_ns'][i]},"
                    f"{float(y[i])!r},{float(out['yhat'][i])!r},{float(out['eoe'][i])!r},{out['spike'][i]},{out['flag'][i]}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", default="clean", help="clean | attack:<k> (k = 0..29, seed 42+k)")
    ap.add_argument("--rate", type=float, default=0.0, help="steps per second (0 = max speed)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--window", action="store_true", help="attack streams only: replay 60 steps [onset-10, onset+50)")
    ap.add_argument("--first", type=int, default=0, help="attack streams only: replay the first N steps of the stream (N=200 shows seed 49 whole)")
    ap.add_argument("--status", action="store_true", help="publish detector status to pi_dashboard.py (localhost UDP)")
    ap.add_argument("--mac", default=None, help="also publish to the Mac dashboard at this IP (needs --status)")
    a = ap.parse_args()
    d = np.load("test_data.npz")
    det = EdgeDetector("model_fnn_s42.npz")
    X = d["X"].astype(np.float64)
    if a.stream == "clean":
        y = d["y_true"]
    else:
        y = d["y_attacked"][int(a.stream.split(":")[1])]
    onset_rel, lab = None, a.stream
    if a.stream != "clean" and a.first:
        k = int(a.stream.split(":")[1])
        a0 = 0
        assert int(d["attack_end"][k]) <= a.first, "attack window is outside the first N steps"
        end_rel = int(d["attack_end"][k])
        X, y, onset_rel, lab = X[:a.first], y[:a.first], int(d["attack_start"][k]), f"plain FNN (161 parameters), seed {42 + k}, first {a.first} steps of the stream"
        d_clean = d["y_true"][:a.first]
    elif a.stream != "clean" and a.window:
        k = int(a.stream.split(":")[1])
        a0 = int(d["attack_start"][k]) - 10
        end_rel = int(d["attack_end"][k]) - a0
        X, y, onset_rel, lab = X[a0:a0 + 60], y[a0:a0 + 60], 10, f"plain FNN (161 parameters), seed {42 + k}, window [{a0},{a0 + 60})"
    from pi_status import Publisher
    seed_v, y_clean = None, None
    if onset_rel is not None:
        seed_v, y_clean = 42 + k, d["y_true"][a0:a0 + len(y)]
    out = replay(det, X, y, a.rate, progress=True,
                 status=Publisher(a.status, mac=a.mac, model="plain FNN") if a.status else None, onset=onset_rel, label=lab,
                 end=(end_rel if onset_rel is not None else None), y_clean=y_clean, seed=seed_v)
    print("first flag steps:", np.flatnonzero(out["flag"])[:10], " total flags:", int(out["flag"].sum()))
    if a.out:
        write_csv(a.out, out, y)
