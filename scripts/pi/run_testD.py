"""
run_testD.py -- orchestrate Test D (live link) over WiFi: for each chosen position start the attacker proxy
and the sender, with pi_receiver.py running on the Pi.

  python3 scripts/pi/run_testD.py --positions 0 12 6        # k = seed-42 (seed 42, 54, 48)

Each run replays the same 60 step window as Test C (steps onset-10 .. onset+49) at 20 steps/s.
Latency is a ROUND TRIP TIME on the Mac clock (Mac sends, Pi echoes, Mac receives). The link is WiFi
(the Mac's hotspot), not Ethernet. Clocks are not compared.
Before and after each run get_throttled on the Pi must be 0x0 (the receiver also samples it during the run);
otherwise the run is discarded and repeated.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

PI = "rpi@192.168.2.49"
PRE = 10
ap = argparse.ArgumentParser()
ap.add_argument("--rate", type=float, default=20.0)
ap.add_argument("--positions", type=int, nargs="+", required=True)
ap.add_argument("--window", type=int, default=60)
ap.add_argument("--outdir", default="results/pi/testD")
ap.add_argument("--max-attempts", type=int, default=3)
a = ap.parse_args()

os.makedirs(a.outdir, exist_ok=True)
os.makedirs(f"{a.outdir}/discarded", exist_ok=True)
d = np.load("results/pi/export/test_data.npz")
ub = float(np.load("results/pi/export/model_fnn_s42.npz")["iqr_ub"])


def ssh(cmd, timeout=30):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", PI, cmd], capture_output=True, text=True,
                          timeout=timeout, stdin=subprocess.DEVNULL).stdout


def throttled():
    return ssh("vcgencmd get_throttled").strip().split("=")[-1]


if "pi_receiver" not in ssh("pgrep -af '[p]i_receiver.py' || true"):
    ssh("cd ~/proj && mkdir -p results/pi && (setsid nohup python3 pi_receiver.py 9002 > results/pi/testD_receiver.log 2>&1 < /dev/null &) ; sleep 1")
    time.sleep(2)
print("receiver:", ssh("pgrep -af '[p]i_receiver.py' | head -1").strip(), flush=True)

log = []
for k in a.positions:
    start = int(d["attack_start"][k]) - PRE
    for attempt in range(a.max_attempts):
        thr0 = throttled()
        rid = k
        gt = f"{a.outdir}/run{rid:02d}_truth.csv"
        snd_log = f"{a.outdir}/run{rid:02d}_sender.csv"
        t0 = time.time()
        prox = subprocess.Popen([sys.executable, "scripts/pi/attacker_proxy.py", "--run-id", str(rid), "--seed", str(42 + k),
                                 "--gt-log", gt, "--rate", str(a.rate), "--ub", str(ub),
                                 "--start", str(start), "--limit", str(a.window)], stdout=subprocess.PIPE, text=True)
        time.sleep(0.8)
        sndr = subprocess.run([sys.executable, "scripts/pi/evse_sender.py", "--run-id", str(rid), "--rate", str(a.rate),
                               "--out", snd_log, "--start", str(start), "--limit", str(a.window)], capture_output=True, text=True)
        pout = prox.communicate(timeout=60)[0]
        time.sleep(1.0)
        thr1 = throttled()
        pj = json.loads(ssh(f"cat ~/proj/results/pi/testD/run{rid:02d}_pi.json"))
        ok = thr0 == "0x0" and thr1 == "0x0" and pj["monitor"]["throttled_ok"]
        print(f"[k={k} seed {42+k} attempt {attempt}] {sndr.stdout.strip()} | {pout.strip()} | throttled before/after "
              f"{thr0}/{thr1}, run-sampled {pj['monitor']['throttled_values']} | Tmax {pj['monitor']['temp_c_max']} C | "
              f"{time.time()-t0:.0f}s -> {'OK' if ok else 'DISCARD'}", flush=True)
        log.append(dict(k=k, seed=42 + k, attempt=attempt, throttled_before=thr0, throttled_after=thr1, monitor=pj["monitor"],
                        valid=ok, window_start=start, window=a.window))
        if ok:
            subprocess.run(["scp", "-q", f"{PI}:~/proj/results/pi/testD/run{rid:02d}_pi.csv",
                            f"{PI}:~/proj/results/pi/testD/run{rid:02d}_pi.json", a.outdir + "/"], stdin=subprocess.DEVNULL)
            break
        for fn in (gt, snd_log):
            shutil.move(fn, f"{a.outdir}/discarded/{os.path.basename(fn)}.attempt{attempt}")
        time.sleep(60)
    else:
        raise SystemExit(f"position {k}: no unthrottled run after {a.max_attempts} attempts")
json.dump(log, open(f"{a.outdir}/testD_runs.json", "w"), indent=1)
