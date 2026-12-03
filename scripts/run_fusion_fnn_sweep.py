#!/usr/bin/env python3
"""
Fusion-FNN End-to-End Sweep Runner
─────────────────────────────────────────────────────────────────
Runs the entire Fusion-FNN experiment unattended: trains all 30 seeds
at both scales (full-archive and single-site, full-history), then runs
the eval_multiseed_fullscale.py sweep with --include-fusion-fnn at
both scales. Every command's full stdout/stderr is saved to its own
log file under logs/fusion_fnn_sweep/, and a manifest.txt records a
timestamped START/DONE/ERROR line per step, so this can be launched
and checked on later rather than watched live.

Resumable: skips training a seed whose checkpoint already exists
(unless --force is passed), so re-running after an interruption picks
up where it left off instead of redoing already-finished work.

Recommended invocation (survives an SSH disconnect):
    nohup python3 scripts/run_fusion_fnn_sweep.py \
        > logs/fusion_fnn_sweep/driver.log 2>&1 &
    disown

Then check progress any time with:
    tail -f logs/fusion_fnn_sweep/manifest.txt

Usage:
    python scripts/run_fusion_fnn_sweep.py                  # everything, both scales
    python scripts/run_fusion_fnn_sweep.py --scales single  # just single-site (faster)
    python scripts/run_fusion_fnn_sweep.py --seeds 42,43,44 # subset, for a quick smoke test
    python scripts/run_fusion_fnn_sweep.py --force          # retrain even if checkpoints exist
    python scripts/run_fusion_fnn_sweep.py --skip-training  # checkpoints already exist, just eval

Requires (same as running the individual commands by hand):
    data/processed/acn_train_clean.csv, acn_estim_clean.csv
    data/processed/acn_train_clean_caltechfull.csv, acn_estim_clean_caltechfull.csv
    Run from an environment with the project's dependencies active
    (e.g. after `conda activate brats`), from the project root.
"""

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(ROOT, "logs", "fusion_fnn_sweep")
CKPT_DIR = os.path.join(ROOT, "checkpoints")
MANIFEST_PATH = os.path.join(LOG_DIR, "manifest.txt")

DEFAULT_SEEDS = list(range(42, 72))


def _log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(MANIFEST_PATH, "a") as f:
        f.write(line + "\n")


def _run(cmd: list, log_path: str):
    """Run cmd, writing its full output to log_path. Returns (returncode, elapsed_seconds)."""
    t0 = time.time()
    with open(log_path, "w") as logf:
        logf.write(f"$ {' '.join(cmd)}\n\n")
        logf.flush()
        proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=ROOT)
    return proc.returncode, time.time() - t0


def train_seed(seed: int, data_suffix: str, ckpt_suffix: str, force: bool) -> bool:
    ckpt_path = os.path.join(CKPT_DIR, f"fusion_fnn_best{ckpt_suffix}.pt")
    label = f"train Fusion-FNN seed={seed} data_suffix={data_suffix!r}"

    if os.path.exists(ckpt_path) and not force:
        _log(f"SKIP  {label} -- checkpoint already exists ({ckpt_path})")
        return True

    log_path = os.path.join(LOG_DIR, f"train_fusion_fnn{ckpt_suffix}.log")
    cmd = [sys.executable, "-m", "src.train.train_fusion_fnn",
           "--seed", str(seed), "--ckpt-suffix", ckpt_suffix]
    if data_suffix:
        cmd += ["--data-suffix", data_suffix]

    _log(f"START {label} -> {os.path.relpath(log_path, ROOT)}")
    rc, elapsed = _run(cmd, log_path)
    if rc == 0:
        _log(f"DONE  {label} -- OK in {elapsed:.1f}s")
    else:
        _log(f"ERROR {label} -- FAILED (exit {rc}) in {elapsed:.1f}s -- "
             f"see {os.path.relpath(log_path, ROOT)}")
    return rc == 0


def run_eval(data_suffix: str) -> bool:
    label = f"eval sweep data_suffix={data_suffix!r}"
    suffix_tag = data_suffix if data_suffix else "_fullarchive"
    log_path = os.path.join(LOG_DIR, f"eval{suffix_tag}.log")
    cmd = [sys.executable, "-m", "src.eval.eval_multiseed_fullscale",
           "--include-fusion-fnn", "--data-suffix", data_suffix]

    _log(f"START {label} -> {os.path.relpath(log_path, ROOT)}")
    rc, elapsed = _run(cmd, log_path)
    if rc == 0:
        _log(f"DONE  {label} -- OK in {elapsed:.1f}s")
    else:
        _log(f"ERROR {label} -- FAILED (exit {rc}) in {elapsed:.1f}s -- "
             f"see {os.path.relpath(log_path, ROOT)}")
    return rc == 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default=None,
                         help="Comma-separated seeds (default: 42..71, 30 seeds).")
    parser.add_argument("--scales", type=str, default="full,single",
                         help="Comma list of scales to run: 'full' (3-site archive), "
                              "'single' (caltechfull). Default runs both.")
    parser.add_argument("--force", action="store_true",
                         help="Retrain even if a checkpoint already exists.")
    parser.add_argument("--skip-training", action="store_true",
                         help="Skip straight to the eval sweeps (checkpoints must already exist).")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else DEFAULT_SEEDS
    scales = [s.strip() for s in args.scales.split(",")]
    for s in scales:
        if s not in ("full", "single"):
            print(f"[ERROR] Unknown scale {s!r} -- must be 'full' or 'single'.")
            sys.exit(1)

    os.makedirs(LOG_DIR, exist_ok=True)
    t_start = time.time()
    _log(f"=== Fusion-FNN sweep starting: {len(seeds)} seeds, scales={scales}, "
         f"force={args.force}, skip_training={args.skip_training} ===")

    failures = []

    if not args.skip_training:
        if "full" in scales:
            for seed in seeds:
                if not train_seed(seed, data_suffix="", ckpt_suffix=f"_seed{seed}", force=args.force):
                    failures.append(f"train full-archive seed {seed}")
        if "single" in scales:
            for seed in seeds:
                if not train_seed(seed, data_suffix="_caltechfull",
                                   ckpt_suffix=f"_caltechfull_seed{seed}", force=args.force):
                    failures.append(f"train single-site seed {seed}")
    else:
        _log("--skip-training set: assuming all checkpoints already exist.")

    if "full" in scales:
        if not run_eval(data_suffix=""):
            failures.append("eval full-archive")
    if "single" in scales:
        if not run_eval(data_suffix="_caltechfull"):
            failures.append("eval single-site")

    elapsed_total = time.time() - t_start
    if failures:
        _log(f"=== Sweep finished in {elapsed_total/60:.1f} min with "
             f"{len(failures)} FAILED step(s): {'; '.join(failures)} ===")
    else:
        _log(f"=== Sweep finished in {elapsed_total/60:.1f} min. All steps succeeded. ===")
    _log(f"Per-step logs: {os.path.relpath(LOG_DIR, ROOT)}/")
    _log("Eval reports: results/multiseed_fullscale_metrics.txt, "
         "results/multiseed_fullscale_metrics_caltechfull.txt")


if __name__ == "__main__":
    main()
