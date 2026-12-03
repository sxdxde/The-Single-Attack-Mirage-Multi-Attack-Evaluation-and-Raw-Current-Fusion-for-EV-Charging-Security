"""
analyze_tests.py -- turn the raw Pi logs into the numbers, figures and table for the TTE paper.

  python3 scripts/pi/analyze_tests.py C      -> results/pi/testC_summary.{csv,json}
  python3 scripts/pi/analyze_tests.py D      -> results/pi/testD_summary.{csv,json}
  python3 scripts/pi/analyze_tests.py figs   -> results/pi/figures/*.pdf|png and results/pi/table_pi_tests.tex

Positions are classified from the logged data, never tuned:
  idle                 the halt changed no reported value (y was already 0 over the window)
  detected             a flag appeared inside the halt window
  changed_below_bound  some reported values changed but no flag appeared in the window
Predicted delay (written before the run, results/pi/test_c_prediction.txt): onset + 4 steps.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
R = os.path.join(ROOT, "results", "pi")
EXP = os.path.join(R, "export")
RATE = 20.0
PRED_DELAY = 4
Q = 5


def read_pi_csv(path):
    """Pi CSVs written under numpy 2.x contain values like np.float64(0.123); strip the wrapper."""
    df = pd.read_csv(path, dtype=str)
    for c in df.columns:
        df[c] = pd.to_numeric(df[c].str.replace(r"np\.float64\((.*)\)", r"\1", regex=True))
    return df


def load():
    d = np.load(f"{EXP}/test_data.npz")
    r = np.load(f"{EXP}/reference_outputs.npz")
    return d, r


def classify(d, k):
    on, en = int(d["attack_start"][k]), int(d["attack_end"][k])
    changed = d["y_attacked"][k][on:en] != d["y_true"][on:en]
    return on, en, int(changed.sum()), (on + int(np.argmax(changed)) if changed.any() else None)


def analyze_c():
    d, r = load()
    rows = []
    for k in range(30):
        seed = 42 + k
        df = read_pi_csv(f"{R}/testC/pos{k:02d}_seed{seed}.csv")          # window rows only; `step` is the absolute index
        a0, a1 = int(df.step.min()), int(df.step.max()) + 1
        on, en, nchg, first_chg = classify(d, k)
        flags = df.step.values[df.flag.values == 1]
        inwin = flags[(flags >= on) & (flags < en)]
        first = int(inwin[0]) if len(inwin) else None
        cat = "idle" if nchg == 0 else ("detected" if first is not None else "changed_below_bound")
        row = dict(k=k, seed=seed, window_start=a0, window_stop=a1, onset=on, end=en, halt_len=en - on, values_changed=nchg,
                   first_changed=first_chg, category=cat, first_flag=first, flags_in_window=int(len(inwin)),
                   flags_outside_halt=int(len(flags) - len(inwin)),
                   pi_equals_laptop_flags=bool((df.flag.values == r["flags_attack"][k][a0:a1]).all()),
                   max_eoe_diff_vs_laptop=float(np.abs(df.eoe.values - r["eoe_attack"][k][a0:a1]).max()))
        if first is not None:
            t_on = float(df.t_arrive_s[df.step == on].iloc[0])
            t_fl = float(df.t_done_s[df.step == first].iloc[0])
            row.update(delay_steps=first - on, delay_s_measured=t_fl - t_on, delay_s_nominal=(first - on) / RATE,
                       agrees_with_prediction=bool(first - on == PRED_DELAY), delay_from_first_changed=first - first_chg)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(f"{R}/testC_summary.csv", index=False)
    det = out[out.category == "detected"]
    summ = dict(n_positions=30, window_steps=60, window_rule="[onset-10, onset+50)", rate_steps_per_s=RATE,
                compression=300 * RATE, predicted_delay_steps=PRED_DELAY,
                n_detected=int(len(det)), n_idle=int((out.category == "idle").sum()),
                n_changed_below_bound=int((out.category == "changed_below_bound").sum()),
                idle_positions=out[out.category == "idle"].seed.tolist(),
                changed_below_bound_positions=out[out.category == "changed_below_bound"].seed.tolist(),
                mean_delay_steps=float(det.delay_steps.mean()) if len(det) else None,
                min_delay_steps=int(det.delay_steps.min()) if len(det) else None,
                max_delay_steps=int(det.delay_steps.max()) if len(det) else None,
                mean_delay_s_measured=float(det.delay_s_measured.mean()) if len(det) else None,
                range_delay_s_measured=[float(det.delay_s_measured.min()), float(det.delay_s_measured.max())] if len(det) else None,
                n_detected_agreeing_with_prediction=int(det.agrees_with_prediction.astype(bool).sum()) if len(det) else 0,
                disagreeing_positions=det[~det.agrees_with_prediction.astype(bool)][["seed", "delay_steps", "first_changed", "onset", "delay_from_first_changed"]].to_dict("records") if len(det) else [],
                all_window_flags_equal_laptop=bool(out.pi_equals_laptop_flags.all()),
                max_eoe_diff_vs_laptop=float(out.max_eoe_diff_vs_laptop.max()),
                flags_outside_halt_total=int(out.flags_outside_halt.sum()))
    mon = json.load(open(f"{R}/testC_monitor.json"))
    pp = mon["per_position"]
    summ["monitor"] = dict(throttled_before_all_0x0=all(p["throttled_before"] == "0x0" for p in pp),
                           throttled_after_all_0x0=all(p["throttled_after"] == "0x0" for p in pp),
                           throttled_all_ok=all(p["monitor"]["throttled_ok"] for p in pp),
                           temp_c_max=max(p["monitor"]["temp_c_max"] for p in pp),
                           arm_mhz_min=min(p["monitor"]["arm_mhz_min"] for p in pp),
                           arm_mhz_max=max(p["monitor"]["arm_mhz_max"] for p in pp),
                           discarded_runs=mon["discarded_runs"])
    json.dump(summ, open(f"{R}/testC_summary.json", "w"), indent=1)
    print(out[["seed", "onset", "values_changed", "first_changed", "category", "first_flag", "delay_steps", "delay_s_measured",
               "agrees_with_prediction", "pi_equals_laptop_flags"]].to_string())
    print(json.dumps(summ, indent=1))


def analyze_d():
    d, r = load()
    runs = [x for x in json.load(open(f"{R}/testD/testD_runs.json")) if x["valid"]]
    rows, rtts = [], []
    for x in runs:
        k, start = x["k"], x["window_start"]
        s = pd.read_csv(f"{R}/testD/run{k:02d}_sender.csv")
        t = pd.read_csv(f"{R}/testD/run{k:02d}_truth.csv")
        p = pd.read_csv(f"{R}/testD/run{k:02d}_pi.csv")
        c = read_pi_csv(f"{R}/testC/pos{k:02d}_seed{42+k}.csv")
        n = len(s)
        rtt = s.rtt_ms.dropna().values
        rtts.append(rtt)
        on_abs, en_abs, nchg, first_chg = classify(d, k)
        on, en = on_abs - start, en_abs - start                      # relative to the window
        assert (t.altered_in_window.values.astype(bool) == d["halt_mask"][k][start:start + n].astype(bool)).all()
        fl = np.flatnonzero(p.flag.values)
        inwin = fl[(fl >= on) & (fl < en)]
        first = int(inwin[0]) if len(inwin) else None
        cat = "idle" if nchg == 0 else ("detected" if first is not None else "changed_below_bound")
        e = s.dropna(subset=["recv_mono_ns"])
        row = dict(k=k, seed=42 + k, window_start=start, onset_rel=on, category=cat, first_flag_rel=first,
                   n_sent=n, n_pi_received=len(p), n_echoes=int(s.rtt_ms.notna().sum()),
                   lost_at_pi=int(n - len(p)), lost_echoes=int(n - s.rtt_ms.notna().sum()),
                   reordered_at_pi=int((np.diff(p.seq.values) != 1).sum()),
                   reordered_echoes=int((np.diff(e.recv_mono_ns.values) < 0).sum()),
                   rtt_median_ms=float(np.median(rtt)), rtt_p99_ms=float(np.percentile(rtt, 99)), rtt_max_ms=float(rtt.max()),
                   values_changed=int(t.value_changed.sum()),
                   flags_equal_testC=bool((p.flag.values == c.flag.values).all()),
                   max_eoe_diff_vs_testC=float(np.abs(p.eoe.values - c.eoe.values).max()),
                   throttled_before=x["throttled_before"], throttled_after=x["throttled_after"],
                   temp_c_max=x["monitor"]["temp_c_max"])
        cc = pd.read_csv(f"{R}/testC_summary.csv").query("k == @k").iloc[0]
        if first is not None:
            row["delay_steps"] = first - on
            row["delay_s_nominal"] = (first - on) / RATE
            # measured on the Mac clock: send time of the onset message -> arrival of the echo carrying the first flag
            row["delay_s_measured_mac"] = float((s.recv_mono_ns[first] - s.send_mono_ns[on]) / 1e9)
            row["delay_s_one_way_less_rtt"] = float(row["delay_s_measured_mac"] - rtt[first] / 2e3)
        row["delay_equals_testC"] = bool((first is None and pd.isna(cc.first_flag)) or
                                         (first is not None and first + start == cc.first_flag))
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(f"{R}/testD_summary.csv", index=False)
    allr = np.concatenate(rtts)
    det = out[out.category == "detected"]
    summ = dict(clock_method="round trip time measured on the Mac clock (Mac sends, Pi echoes, Mac receives); Pi and Mac clocks not compared (Pi clock was about 5 s behind the Mac)",
                link="WiFi (the Mac's hotspot), not Ethernet; path sender -> attacker proxy (localhost) -> Pi and back",
                wifi_power_save="off (iw dev wlan0 get power_save)", n_runs=len(out), window_steps=60, rate_steps_per_s=RATE,
                positions=out[["seed", "category"]].to_dict("records"),
                n_messages=int(out.n_sent.sum()), rtt_median_ms=float(np.median(allr)), rtt_p99_ms=float(np.percentile(allr, 99)),
                rtt_mean_ms=float(allr.mean()), rtt_max_ms=float(allr.max()), rtt_min_ms=float(allr.min()),
                lost_at_pi=int(out.lost_at_pi.sum()), lost_echoes=int(out.lost_echoes.sum()),
                reordered_at_pi=int(out.reordered_at_pi.sum()), reordered_echoes=int(out.reordered_echoes.sum()),
                detected=det[["seed", "delay_steps", "delay_s_nominal", "delay_s_measured_mac"]].to_dict("records"),
                all_flags_identical_to_testC=bool(out.flags_equal_testC.all()),
                all_delays_equal_testC=bool(out.delay_equals_testC.all()),
                max_eoe_diff_vs_testC=float(out.max_eoe_diff_vs_testC.max()),
                all_throttled_0x0_before_after=bool(((out.throttled_before == "0x0") & (out.throttled_after == "0x0")).all()))
    json.dump(summ, open(f"{R}/testD_summary.json", "w"), indent=1)
    print(out.T.to_string())
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    {"C": analyze_c, "D": analyze_d}[sys.argv[1]]()
