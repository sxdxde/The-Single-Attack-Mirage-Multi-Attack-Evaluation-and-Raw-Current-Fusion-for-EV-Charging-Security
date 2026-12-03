"""
Raw-telemetry coverage of the exact 169-session matched-scale subset (paper Table VI setting)
─────────────────────────────────────────────────────────────────
The archive-wide coverage claim (median raw-sample interval 4.00 s, >=98% of
sampled sessions with a computable interval) was checked on the first 200 files
per site (phase4_coverage_check.py). This script applies the SAME session-level
method to exactly the 169 sessions in data/processed/acn_{train,estim}_clean_paperwindow.csv
(session ID = raw file stem), and adds a bin-level check that matters for Modality B:
what fraction of 5-minute bins have fewer than four raw samples (where the spectral
features are set to 0, Section IV-F) or a degenerate spectrum.

    python scripts/coverage_check_subset.py
Output: results/phase1_subset_coverage.txt
"""
import gzip
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC = os.path.join(ROOT, "data", "ACN-Data-Static", "time series data", "caltech")
PROC = os.path.join(ROOT, "data", "processed")
sys.path.insert(0, ROOT)
from src.data.preprocess_static import _spectral_features  # same function the features use


def read_gz(fp):
    try:
        with gzip.open(fp, "rt") as g:
            df = pd.read_csv(g, index_col=0, parse_dates=False)
        return None if df.empty or "Charging Current (A)" not in df.columns else df
    except Exception:
        return None


def session_interval(df):
    idx = pd.to_datetime(df.index, format="ISO8601", utc=True, errors="coerce").dropna()
    if len(idx) < 3:
        return None
    d = idx.to_series().diff().dt.total_seconds().dropna()
    d = d[d > 0]
    return float(np.median(d)) if len(d) else None


def bin_stats(df):
    """Per 5-min bin: raw sample count and whether the spectral features are degenerate,
    using the same binning as preprocess_static.process_session."""
    df = df.dropna(subset=["Charging Current (A)"])
    df.index = pd.to_datetime(df.index, format="ISO8601", utc=True)
    res = df.resample("5min").agg({"Charging Current (A)": "mean"}).dropna()
    if len(res) < 2:
        return []
    edges = pd.date_range(res.index[0], periods=len(res) + 1, freq="5min")
    idx = np.clip(np.searchsorted(edges.values, df.index.values, side="right") - 1, 0, len(res) - 1)
    cur = df["Charging Current (A)"].values.astype(np.float64)
    bounds = np.searchsorted(idx, np.arange(len(res) + 1))
    out = []
    for t in range(len(res)):
        seg = cur[bounds[t]:bounds[t + 1]]
        n = len(seg)
        hf, ent = _spectral_features(seg) if n else (0.0, 0.0)
        out.append((n, float(seg.mean()) if n else 0.0, hf == 0.0 and ent == 0.0))
    return out


def summarize(label, files, lines):
    med, readable, nbins, low, active, active_low, active_degen, counts = [], 0, 0, 0, 0, 0, 0, []
    for fp in files:
        df = read_gz(fp)
        if df is None:
            continue
        readable += 1
        m = session_interval(df)
        if m is not None:
            med.append(m)
        for n, mean_cur, degen in bin_stats(df):
            nbins += 1
            counts.append(n)
            low += n < 4
            if mean_cur > 0.5:
                active += 1
                active_low += n < 4
                active_degen += degen
    med = np.array(med)
    lines += [f"{label}",
              f"  files={len(files)} readable={readable} sessions_with_computable_interval={len(med)} "
              f"({100 * len(med) / max(1, len(files)):.1f}% of files)",
              f"  median raw-sample interval: median={np.median(med):.2f}s  p90={np.percentile(med, 90):.2f}s  "
              f"sessions with median<=4s: {100 * (med <= 4.0).mean():.1f}%",
              f"  5-min bins={nbins:,}; median raw samples/bin={np.median(counts):.0f}; "
              f"bins with <4 raw samples: {100 * low / nbins:.2f}%",
              f"  ACTIVE bins (mean current>0.5A)={active:,}: with <4 raw samples {100 * active_low / max(1, active):.2f}%, "
              f"with spectral features forced to 0: {100 * active_degen / max(1, active):.2f}%", ""]


def main():
    ids = set()
    for name in ("acn_train_clean_paperwindow.csv", "acn_estim_clean_paperwindow.csv"):
        ids |= set(pd.read_csv(os.path.join(PROC, name), usecols=["sessionID"])["sessionID"].unique())
    idx = {}
    for root, _, names in os.walk(STATIC):
        for n in names:
            if n.endswith(".csv.gz"):
                idx[n[:-7]] = os.path.join(root, n)
    files = [idx[i] for i in sorted(ids) if i in idx]
    lines = [f"subset session IDs from processed CSVs: {len(ids)}; matched to raw files: {len(files)}", ""]
    summarize("169-session matched-scale subset (Table VI data)", files, lines)
    ref = sorted(idx.values())[:200]  # same 'first 200 caltech files' convention as the archive-wide check
    summarize("Reference: first 200 caltech files (archive-wide check convention)", ref, lines)
    open(os.path.join(ROOT, "results", "phase1_subset_coverage.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
