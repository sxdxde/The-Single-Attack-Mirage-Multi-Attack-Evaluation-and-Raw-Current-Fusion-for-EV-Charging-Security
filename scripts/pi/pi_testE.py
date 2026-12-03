"""
pi_testE.py -- Test E on the Raspberry Pi: edge cost of the raw current branch (run on the Pi, from ~/proj).

  python3 pi_testE.py            equivalence on 200 samples, then latency

Files in ~/proj: model_fusion_fnn_s42.npz, test_data_e.npz, reference_e.npz (Test E export),
model_fnn_s42.npz (plain FNN of Tests A to D, used as the baseline on the same x_a rows).

Part 1, equivalence: stream the 200 samples in order, features computed from the raw samples, f(t-2) taken from the
previous step. Compare with the laptop (PyTorch float32) output: yhat, EoE, scaled x_b, unscaled features.
Part 2, latency: per step, features and model separately, plus the full step (features + model + EoE), for
Fusion-FNN and for plain FNN (model + EoE) on the same x_a rows. 3 repeats x 10,000 timed passes after 1,000
warm up, GC off inside the timed loops. get_throttled is read before and after every repeat; a repeat with
anything other than 0x0 is discarded and repeated. Refuses to run while pi_dashboard.py is up.
"""
import gc
import json
import os
import platform
import time

import numpy as np

from pi_detector import EdgeDetector
from pi_fusion import FusionEdge
from pi_monitor import snapshot, refuse_if_dashboard

OUT = "results/pi"
os.makedirs(OUT, exist_ok=True)
REPEATS, N_TIMED, WARM, MAX_EXTRA = 3, 10000, 1000, 4


def pct(a, p):
    return float(np.percentile(a, p))


def main():
    refuse_if_dashboard("E")
    fe = FusionEdge("model_fusion_fnn_s42.npz")
    fnn = EdgeDetector("model_fnn_s42.npz")
    d, r = np.load("test_data_e.npz"), np.load("reference_e.npz")
    xa, y = d["x_a"].astype(np.float64), d["y_true"]
    flat, st, ln, i1, i2 = d["seg_flat"], d["seg_start"], d["seg_len"], d["idx1"], d["idx2"]
    n = len(y)
    seg = lambda b: flat[st[b]:st[b] + ln[b]]

    # ------------------------------------------------ Part 1: equivalence
    s0 = snapshot()
    yhat, eoe, xb_all, f1_unscaled = np.zeros(n), np.zeros(n), np.zeros((n, 8)), np.zeros((n, 4))
    prev_f1 = None
    for i in range(n):
        f1 = fe.features(seg(i1[i]))
        f2 = prev_f1 if (i > 0 and i2[i] == i1[i - 1]) else fe.features(seg(i2[i]))
        xb = np.concatenate([f1, f2])
        yhat[i] = fe.forward(xa[i], xb)
        eoe[i] = abs(y[i] - yhat[i])
        xb_all[i] = xb
        f1_unscaled[i] = (f1 - fe.raw_min) / fe.raw_scale
        prev_f1 = f1
    eq = dict(n_samples=n, max_abs_yhat_diff=float(np.abs(yhat - r["yhat"]).max()),
              max_abs_eoe_diff=float(np.abs(eoe - r["eoe"]).max()),
              max_abs_xb_diff_scaled=float(np.abs(xb_all - r["x_b"]).max()),
              max_abs_feature_diff_unscaled=float(np.abs(f1_unscaled - r["feat_t1_csv"]).max()),
              mean_eoe=float(eoe.mean()), session_starts_recomputed=int(sum(1 for i in range(n) if not (i > 0 and i2[i] == i1[i - 1]))))
    print("Part 1 equivalence:", json.dumps(eq), flush=True)

    # ------------------------------------------------ Part 2: latency
    # fixed inputs for the timed loops (computed above, outside the timing)
    f2_scaled = [xb_all[i, 4:] for i in range(n)]
    perf = time.perf_counter_ns
    names = ["features", "model_fusion", "model_fnn", "step_fusion", "step_fnn"]

    def make(name):
        if name == "features":
            return lambda i: fe.features(seg(i1[i]))
        if name == "model_fusion":
            return lambda i: fe.forward(xa[i], xb_all[i])
        if name == "model_fnn":
            return lambda i: fnn.forward(xa[i])
        if name == "step_fusion":
            def f(i):
                xb = np.concatenate([fe.features(seg(i1[i])), f2_scaled[i]])
                return abs(y[i] - fe.forward(xa[i], xb))
            return f
        def g(i):
            return abs(y[i] - fnn.forward(xa[i]))
        return g
    fns = {k: make(k) for k in names}

    reps, discards, attempt = [], [], 0
    gc.collect()
    while len(reps) < REPEATS and attempt < REPEATS + MAX_EXTRA:
        attempt += 1
        before = snapshot()
        if before["throttled"] != "0x0":
            discards.append(dict(attempt=attempt, why=f"throttled before {before['throttled']}"))
            print("DISCARDED:", discards[-1], flush=True); time.sleep(60); continue
        lat = {}
        for name in names:
            f = fns[name]
            for j in range(WARM):
                f(j % n)
            arr = np.zeros(N_TIMED, dtype=np.int64)
            gc.disable()
            for j in range(N_TIMED):
                i = j % n
                t = perf()
                f(i)
                arr[j] = perf() - t
            gc.enable()
            lat[name] = arr / 1e6
        after = snapshot()
        if after["throttled"] != "0x0":
            discards.append(dict(attempt=attempt, why=f"throttled after {after['throttled']}"))
            print("DISCARDED:", discards[-1], flush=True); time.sleep(60); continue
        rep = dict(rep=len(reps) + 1, before=before, after=after)
        for name in names:
            a = lat[name]
            rep[name] = dict(mean_ms=float(a.mean()), median_ms=pct(a, 50), p95_ms=pct(a, 95), p99_ms=pct(a, 99), max_ms=float(a.max()))
            np.save(f"{OUT}/testE_{name}_ns_rep{rep['rep']}.npy", (a * 1e6).astype(np.int64))
        reps.append(rep)
        print(f"rep {rep['rep']}: " + "  ".join(f"{k} med {rep[k]['median_ms']:.4f}" for k in names) +
              f" | T {before['temp_c']}->{after['temp_c']} C f={after['arm_mhz']} MHz thr {before['throttled']}/{after['throttled']}", flush=True)
        time.sleep(15)

    def agg(name, key):
        v = [rp[name][key] for rp in reps]
        return dict(mean=float(np.mean(v)), min=float(min(v)), max=float(max(v)), range=float(max(v) - min(v)))
    summary = {name: {k: agg(name, k) for k in ("mean_ms", "median_ms", "p95_ms", "p99_ms", "max_ms")} for name in names}
    ratio = dict(
        model_only_median=summary["model_fusion"]["median_ms"]["mean"] / summary["model_fnn"]["median_ms"]["mean"],
        full_step_median=summary["step_fusion"]["median_ms"]["mean"] / summary["step_fnn"]["median_ms"]["mean"],
        full_step_mean=summary["step_fusion"]["mean_ms"]["mean"] / summary["step_fnn"]["mean_ms"]["mean"],
        full_step_p99=summary["step_fusion"]["p99_ms"]["mean"] / summary["step_fnn"]["p99_ms"]["mean"],
        features_share_of_fusion_step=summary["features"]["median_ms"]["mean"] / summary["step_fusion"]["median_ms"]["mean"],
        fusion_step_median_per_5min_interval=summary["step_fusion"]["median_ms"]["mean"] / 300000.0)
    seg_lens = ln[np.unique(i1)]
    res = dict(test="E", equivalence=eq, repeats=len(reps), n_timed=N_TIMED, warmup=WARM, discarded=discards,
               summary=summary, ratio_fusion_to_fnn=ratio, reps=reps,
               raw_samples_per_bin=dict(min=int(seg_lens.min()), median=float(np.median(seg_lens)), max=int(seg_lens.max())),
               params=dict(fusion_fnn=201, fnn=161), snapshot_start=s0, snapshot_end=snapshot(),
               host=platform.node(), python=platform.python_version(), numpy=np.__version__, gc_disabled_in_timed_loop=True,
               pi_dashboard_running=False)
    json.dump(res, open(f"{OUT}/testE_fusion_cost.json", "w"), indent=1)
    print("ratios (Fusion-FNN / FNN):", json.dumps(ratio))


if __name__ == "__main__":
    main()
