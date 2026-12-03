"""
Modality B Ablation — Does Fusion-NARX's Edge Come From Information or Capacity?
─────────────────────────────────────────────────────────────────
A reviewer-motivated control: even if the Fusion-NARX vs. NARX F1 gap
clears significance at n=30 (see eval_multiseed_fullscale.py), that alone
doesn't prove the raw-telemetry content of Modality B is what matters —
Fusion-NARX also has 50 more parameters than plain NARX, and more
capacity alone can sometimes help a little regardless of what it's fed.

This compares real Fusion-NARX against a parameter-matched, architecture-
identical control trained with train_fusion_narx.py's --ablate-modality-b
flag: Modality B's rows are shuffled post-windowing, breaking the real
correspondence between a session's raw-telemetry summary and its true
target while preserving Modality B's feature distribution and the model's
exact parameter count. If real Fusion-NARX beats the ablated version by a
significant, consistent margin, that is direct evidence the telemetry
CONTENT matters, not just the extra capacity. If they perform the same,
Fusion-NARX's edge (if any) is attributable to capacity, not information
— an important, honest distinction for the architectural claim.

Requires both real and ablated checkpoints for the same seeds, e.g. for
seeds 42..46 (5 seeds is enough for this control; it is not the primary
power analysis):
    for s in $(seq 42 46); do
      python -m src.train.train_fusion_narx --seed $s --ckpt-suffix _seed$s
      python -m src.train.train_fusion_narx --seed $s --ckpt-suffix _ablateseed$s --ablate-modality-b
    done

Usage:
    python -m src.eval.eval_ablation_modality_b
    python -m src.eval.eval_ablation_modality_b --seeds 42,43,44,45,46

Output:
    results/ablation_modality_b_metrics.txt
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.models.fusion_narx import FusionNARXNet
from src.eval.eval_fusion_narx import get_eoe_fusion, eval_pipeline
from src.eval.eval_multiseed_fullscale import _load_fusion_raw, _require, EVAL_SEED, CKPT_DIR, PROC_DIR

OUT_DIR = os.path.join(ROOT, "results")
os.makedirs(OUT_DIR, exist_ok=True)

DEFAULT_SEEDS = list(range(42, 47))  # 5 seeds is enough for this control


def _eval_variant(ckpt_path, fd):
    _require(ckpt_path, f"Missing checkpoint: {ckpt_path}")
    model = FusionNARXNet(fd["Xa_tr"].shape[1], fd["Xb_tr"].shape[1], 10, 4)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    y_tr_true, y_tr_pred, eoe_tr = get_eoe_fusion(model, fd["Xa_tr"], fd["Xb_tr"], fd["y_tr_w"], fd["scaler_y"])
    y_es_true, y_es_pred, _ = get_eoe_fusion(model, fd["Xa_es"], fd["Xb_es"], fd["y_es_w"], fd["scaler_y"])
    r = eval_pipeline(y_tr_true, y_tr_pred, eoe_tr, y_es_true, y_es_pred,
                       fd["r_tr_w"], fd["r_es_w"], seed=EVAL_SEED)
    m = r["combined"]
    m["noise_floor_mean"] = float(np.mean(eoe_tr))
    return m


def main(seeds):
    train_csv = os.path.join(PROC_DIR, "acn_train_clean.csv")
    estim_csv = os.path.join(PROC_DIR, "acn_estim_clean.csv")
    _require(train_csv, "Run src/data/preprocess_static.py first.")

    df_train = pd.read_csv(train_csv)
    df_estim = pd.read_csv(estim_csv)
    for col in ["connectionTime"]:
        if col in df_train.columns:
            df_train[col] = pd.to_datetime(df_train[col], utc=True)
            df_estim[col] = pd.to_datetime(df_estim[col], utc=True)

    print(f"[INFO] Modality B ablation control, seeds: {seeds}")
    fd = _load_fusion_raw(df_train, df_estim)

    per_seed = {}
    for seed in seeds:
        print(f"[INFO] Evaluating seed {seed}...")
        real_ckpt = os.path.join(CKPT_DIR, f"fusion_narx_best_seed{seed}.pt")
        ablate_ckpt = os.path.join(CKPT_DIR, f"fusion_narx_best_ablateseed{seed}.pt")
        per_seed[seed] = {
            "Real": _eval_variant(real_ckpt, fd),
            "Ablated": _eval_variant(ablate_ckpt, fd),
        }

    f1_real = np.array([per_seed[s]["Real"]["f1"] for s in seeds])
    f1_ablate = np.array([per_seed[s]["Ablated"]["f1"] for s in seeds])
    noise_real = np.array([per_seed[s]["Real"]["noise_floor_mean"] for s in seeds])
    noise_ablate = np.array([per_seed[s]["Ablated"]["noise_floor_mean"] for s in seeds])

    f1_diff = f1_real - f1_ablate
    t_stat, t_p = stats.ttest_rel(f1_real, f1_ablate)
    try:
        w_stat, w_p = stats.wilcoxon(f1_real, f1_ablate)
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")

    lines = [
        "=" * 96,
        f"  Modality B Ablation Control -- Real vs.\\ Shuffled Modality B, {len(seeds)} seeds",
        "=" * 96,
        "",
        f"  {'Variant':<12}{'F1 (mean+/-std)':>20}{'Noise floor (mean)':>22}",
        "-" * 96,
        f"  {'Real':<12}{np.mean(f1_real)*100:>10.2f}+/-{np.std(f1_real)*100:<6.2f}%{np.mean(noise_real):>20.6e}",
        f"  {'Ablated':<12}{np.mean(f1_ablate)*100:>10.2f}+/-{np.std(f1_ablate)*100:<6.2f}%{np.mean(noise_ablate):>20.6e}",
        "",
        "  Per-seed F1 (%):",
        "  " + "".join(f"{'seed'+str(s):>10}" for s in seeds),
        "  Real:    " + "".join(f"{per_seed[s]['Real']['f1']*100:>9.2f}%" for s in seeds),
        "  Ablated: " + "".join(f"{per_seed[s]['Ablated']['f1']*100:>9.2f}%" for s in seeds),
        "",
        f"  Mean paired F1 difference (Real - Ablated): {np.mean(f1_diff)*100:+.3f} pp",
        f"  Paired t-test:        t={t_stat:.3f}  p={t_p:.4f}"
        + ("  (not significant)" if t_p >= 0.05 else "  (significant at alpha=0.05)"),
        f"  Wilcoxon signed-rank: W={w_stat:.3f}  p={w_p:.4f}"
        + ("  (not significant)" if w_p >= 0.05 else "  (significant at alpha=0.05)"),
        "",
        "  Interpretation: if Real significantly beats Ablated, the improvement is",
        "  attributable to Modality B's actual information content, not merely its",
        "  50 extra parameters of capacity. If they are statistically indistinguishable,",
        "  Fusion-NARX's edge (if any) is a capacity effect, not an information effect.",
        "",
        "=" * 96,
    ]

    print("\n".join(lines))
    report_path = os.path.join(OUT_DIR, "ablation_modality_b_metrics.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    print(f"\n[DONE] Report -> {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default=None,
                        help="Comma-separated seeds (default: 42..46, 5 seeds). Each needs "
                             "both `fusion_narx_best_seed<N>.pt` (real) and "
                             "`fusion_narx_best_ablateseed<N>.pt` (--ablate-modality-b) checkpoints.")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else DEFAULT_SEEDS
    main(seeds)
