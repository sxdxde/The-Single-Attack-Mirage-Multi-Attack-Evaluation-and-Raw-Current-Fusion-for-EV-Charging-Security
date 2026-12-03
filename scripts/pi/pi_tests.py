"""
pi_tests.py -- Tests A, B, C on the Raspberry Pi 4 (run on the Pi, from ~/proj).

  python3 pi_tests.py A          equivalence vs laptop reference
  python3 pi_tests.py B          latency, 3 repeats x 10,000 passes (+1,000 warm up each)
  python3 pi_tests.py C [rate]   detection delay: 60 step window around each of the 30 onsets (default 20 steps/s)

Raw logs go to results/pi/ (on the Pi: ~/proj/results/pi/). Any run whose get_throttled is not 0x0
at start or end is discarded and repeated (the discard is logged in discards.log).
"""
import gc
import json
import os
import platform
import sys
import time

import numpy as np

from pi_detector import EdgeDetector
from pi_monitor import snapshot, Sampler, summarize, refuse_if_dashboard
from pi_replay import replay, write_csv

OUT = "results/pi"
os.makedirs(OUT, exist_ok=True)
MAX_ATTEMPTS = 4


def log_discard(test, why, extra=None):
    with open(f"{OUT}/discards.log", "a") as f:
        f.write(json.dumps(dict(test=test, why=why, wall=time.time(), extra=extra)) + "\n")
    print(f"DISCARDED {test}: {why}", flush=True)


def load():
    d = np.load("test_data.npz")
    return EdgeDetector("model_fnn_s42.npz"), d["X"].astype(np.float64), d


# ---------------------------------------------------------------- Test A
def test_a():
    det, X, d = load()
    r = np.load("reference_outputs.npz")
    s0 = snapshot()
    streams = [("clean", d["y_true"], r["eoe_clean"], r["yhat_clean"], r["flags_clean"])]
    for k in range(30):
        streams.append((f"seed{42+k}", d["y_attacked"][k], r["eoe_attack"][k], r["yhat_attack"][k], r["flags_attack"][k]))
    rows, max_de, max_dy, tot_flag_diff, n_steps = [], 0.0, 0.0, 0, 0
    flag_diff_detail = []
    for name, y, eoe_ref, yhat_ref, fl_ref in streams:
        o = replay(det, X, y, rate=0.0)
        de = float(np.abs(o["eoe"] - eoe_ref).max())
        dy = float(np.abs(o["yhat"] - yhat_ref).max())
        diff = np.flatnonzero(o["flag"] != fl_ref)
        # sign-aware proximity of any mismatching spike to the bound (for cause analysis)
        for i in diff:
            flag_diff_detail.append(dict(stream=name, step=int(i), pi_eoe=float(o["eoe"][i]),
                                         ref_eoe=float(eoe_ref[i]), ub=det.ub))
        rows.append(dict(stream=name, max_abs_eoe_diff=de, max_abs_yhat_diff=dy, flag_diffs=int(len(diff))))
        max_de, max_dy, tot_flag_diff, n_steps = max(max_de, de), max(max_dy, dy), tot_flag_diff + len(diff), n_steps + len(y)
    # spike-level comparison too (stricter than flags)
    spike_diff = 0
    for k, (name, y, eoe_ref, _, _) in enumerate(streams):
        o = replay(det, X, y, rate=0.0)
        ref_sp = (eoe_ref > det.ub) | (eoe_ref < det.lb)
        spike_diff += int((o["spike"].astype(bool) != ref_sp).sum())
    s1 = snapshot()
    res = dict(test="A", n_streams=len(streams), n_steps=n_steps, max_abs_eoe_diff=max_de, max_abs_yhat_diff=max_dy,
               steps_with_flag_difference=tot_flag_diff, steps_with_spike_difference=spike_diff,
               flag_diff_detail=flag_diff_detail, per_stream=rows, monitor=dict(start=s0, end=s1),
               host=platform.node(), python=platform.python_version(), numpy=np.__version__)
    json.dump(res, open(f"{OUT}/testA_equivalence.json", "w"), indent=1)
    print(f"Test A: {len(streams)} streams, {n_steps} steps; max|dEoE|={max_de:.3e}  max|dyhat|={max_dy:.3e}  "
          f"flag-difference steps={tot_flag_diff}  spike-difference steps={spike_diff}  throttled={s1['throttled']}")


# ---------------------------------------------------------------- Test B
def pct(a, p):
    return float(np.percentile(a, p))


def test_b(repeats=3, n=10000, warm=1000):
    refuse_if_dashboard("B")
    det, X, d = load()
    y = d["y_true"]
    N = len(y)
    results, discards = [], 0
    gc.collect()
    attempt = 0
    while len(results) < repeats and attempt < repeats + MAX_ATTEMPTS:
        attempt += 1
        s0 = snapshot()
        if s0["throttled"] != "0x0":
            log_discard("B", f"throttled at start {s0['throttled']}", dict(attempt=attempt)); discards += 1
            time.sleep(60); continue
        det.reset()
        perf = time.perf_counter_ns
        step = det.step
        for i in range(warm):
            step(X[i % N], y[i % N])
        lat = np.zeros(n, dtype=np.int64)
        gc.disable()      # GC off inside the timed loop only; re-enabled right after
        for j in range(n):
            i = j % N
            xi, yi = X[i], y[i]
            t = perf()
            step(xi, yi)
            lat[j] = perf() - t
        gc.enable()
        s1 = snapshot()   # taken immediately after the loop, CPU still at load frequency
        if s1["throttled"] != "0x0":
            log_discard("B", f"throttled at end {s1['throttled']}", dict(attempt=attempt)); discards += 1
            time.sleep(60); continue
        ms = lat / 1e6
        np.save(f"{OUT}/testB_latency_ns_rep{len(results)+1}.npy", lat)
        results.append(dict(rep=len(results) + 1, mean_ms=float(ms.mean()), median_ms=pct(ms, 50), p95_ms=pct(ms, 95),
                            p99_ms=pct(ms, 99), max_ms=float(ms.max()), min_ms=float(ms.min()),
                            monitor_start=s0, monitor_end=s1))
        print(f"B rep {len(results)}: mean {ms.mean():.4f} med {pct(ms,50):.4f} p95 {pct(ms,95):.4f} "
              f"p99 {pct(ms,99):.4f} max {ms.max():.4f} ms  T={s0['temp_c']}->{s1['temp_c']}C f={s1['arm_mhz']}MHz thr={s1['throttled']}",
              flush=True)
        time.sleep(20)
    keys = ["mean_ms", "median_ms", "p95_ms", "p99_ms", "max_ms"]
    spread = {k: dict(min=min(r[k] for r in results), max=max(r[k] for r in results),
                      range=max(r[k] for r in results) - min(r[k] for r in results),
                      mean=float(np.mean([r[k] for r in results]))) for k in keys}
    pooled = np.concatenate([np.load(f"{OUT}/testB_latency_ns_rep{r['rep']}.npy") for r in results]) / 1e6
    res = dict(test="B", repeats=len(results), n_per_repeat=n, warmup=warm, discarded_runs=discards, reps=results,
               spread=spread, pooled=dict(mean_ms=float(pooled.mean()), median_ms=pct(pooled, 50), p95_ms=pct(pooled, 95),
                                          p99_ms=pct(pooled, 99), max_ms=float(pooled.max())),
               ratio_to_5min_interval_median=spread["median_ms"]["mean"] / 300000.0,
               ratio_to_5min_interval_p99=spread["p99_ms"]["mean"] / 300000.0,
               ratio_to_5min_interval_max=spread["max_ms"]["max"] / 300000.0,
               ram_rss_mb=results[-1]["monitor_end"]["rss_mb"], ram_used_mb=results[-1]["monitor_end"]["mem_used_mb"],
               host=platform.node(), python=platform.python_version(), numpy=np.__version__, gc_disabled_in_timed_loop=True)
    json.dump(res, open(f"{OUT}/testB_latency.json", "w"), indent=1)
    print("Test B pooled:", res["pooled"], " discarded:", discards)


# ---------------------------------------------------------------- Test C
PRE, POST = 10, 50        # window = steps [onset-10, onset+50): 60 steps


def test_c(rate=20.0):
    """Windowed replay: only 60 steps around each onset, at `rate` steps/s (rate x 300 s = time compression).
    The window is positional only; the detector never sees the halt mask."""
    det, X, d = load()
    os.makedirs(f"{OUT}/testC", exist_ok=True)
    summary, discards = [], 0
    for k in range(30):
        seed = 42 + k
        a0 = int(d["attack_start"][k]) - PRE
        a1 = a0 + PRE + POST
        assert a0 >= 0 and a1 <= len(d["y_true"])
        yw = d["y_attacked"][k][a0:a1]
        for attempt in range(MAX_ATTEMPTS):
            before = snapshot()                      # get_throttled before the run
            samp = Sampler(period=1.0).start()
            o = replay(det, X[a0:a1], yw, rate=rate)
            mon = samp.stop()
            after = snapshot()                       # get_throttled after the run
            sm = summarize(mon + [before, after])
            if not sm["throttled_ok"]:
                log_discard("C", f"throttling seen {sm['throttled_values']}", dict(seed=seed, attempt=attempt)); discards += 1
                time.sleep(60); continue
            break
        else:
            raise SystemExit(f"Test C seed {seed}: could not obtain an unthrottled run")
        write_csv(f"{OUT}/testC/pos{k:02d}_seed{seed}.csv", o, yw, offset=a0)
        summary.append(dict(k=k, seed=seed, window=[a0, a1], throttled_before=before["throttled"],
                            throttled_after=after["throttled"], monitor=sm, n_flags=int(o["flag"].sum())))
        print(f"C pos {k:02d} seed {seed}: window [{a0},{a1}) flags={int(o['flag'].sum())} "
              f"thr before/after={before['throttled']}/{after['throttled']} T<={sm['temp_c_max']}C "
              f"f={sm['arm_mhz_min']}-{sm['arm_mhz_max']}MHz", flush=True)
        time.sleep(1.0)
    json.dump(dict(test="C", rate_steps_per_s=rate, compression=300 * rate, window_rule=f"[onset-{PRE}, onset+{POST})",
                   window_steps=PRE + POST, discarded_runs=discards, per_position=summary),
              open(f"{OUT}/testC_monitor.json", "w"), indent=1)


if __name__ == "__main__":
    t = sys.argv[1]
    if t == "A":
        test_a()
    elif t == "B":
        test_b()
    elif t == "C":
        test_c(float(sys.argv[2]) if len(sys.argv) > 2 else 20.0)
