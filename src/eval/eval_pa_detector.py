"""
Matched-scale evaluation of PA-IF-CUSUM and its ablations (same 169-session caltech subset, same single-halt
attack as Table III) on the seed-42 matched-scale NARX / Fusion-NARX / FNN / Fusion-FNN models.

Variants (all fixed by mechanism, none tuned):
  base_iqr      base paper's rule: bound from clean estimation-set error, sliding persistence (q=5)     [published rule]
  pub_ifcusum   existing IF-CUSUM, low-prevalence fallback (train-slice threshold, IF AND persistence)  [Table III]
  base_iqr_bf   base_iqr + retroactive run labeling                                                    [ablation]
  hc_only       held-out-calibrated threshold, sliding persistence                                     [ablation]
  bf_only       train-slice threshold + retroactive run labeling                                       [ablation]
  pa            held-out-calibrated threshold + retroactive run labeling = PA-IF-CUSUM low-prev branch  [proposed]

Attack positions: PRIMARY = seeds 42..71 (the 30 positions of Table III); CONFIRM = seeds 100..129, positions that
were never used while the detector was designed. Also records, per position, how much of the halted window actually
differs from the clean signal (a halt that falls in an idle period changes nothing and is undetectable).

    python -m src.eval.eval_pa_detector
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.eval.eval_matched_scale import load_data, load_estimator, _attack
from src.eval.eval_fusion_narx import eval_pipeline
from src.eval.eval_paper_replication import iqr_evaluate
from src.eval.evaluate import compute_iqr_bounds, flag_spikes, inject_single_halt_attack_proportional
from src.eval.detector_pipeline import metrics
from src.eval.pa_detector import runs_backfill, persistence, iqr_threshold, heldout_clean_eoe, pa_low_prevalence

SUFFIX = "_matched_seed42"
KINDS = ("narx", "fusion_narx", "fnn", "fusion_fnn")
PRIMARY = list(range(42, 72))
CONFIRM = list(range(100, 130))
Q = 5


def one(e, seed):
    y_true, y_pred = e["y_es_true"], e["y_es_pred"]
    y_att, gt = _attack(y_true, seed)
    eoe_att = np.abs(y_att - y_pred)
    out = {}
    # base paper's rule (published form) and with run labeling
    _, ub = compute_iqr_bounds(np.abs(y_true - y_pred), k=5.0)
    spikes = flag_spikes(eoe_att, -np.inf, ub)
    out["base_iqr"] = metrics(gt, persistence(spikes, Q))
    out["base_iqr_bf"] = metrics(gt, runs_backfill(spikes, Q))
    # existing IF-CUSUM (low-prevalence fallback) from the unchanged pipeline
    r = eval_pipeline(e["y_tr_true"], e["y_tr_pred"], e["eoe_tr"], y_true, y_pred, e["r_tr_w"], e["r_es_w"],
                      seed=seed, attack_fn=_attack)
    out["pub_ifcusum"] = r["combined"]
    h_train = r["h"]
    # ablations and proposed
    pa_lbl, h_hc = pa_low_prevalence(eoe_att, e["eoe_tr"], Q)
    out["pa"] = metrics(gt, pa_lbl)
    out["hc_only"] = metrics(gt, persistence(eoe_att >= h_hc, Q))
    out["bf_only"] = metrics(gt, runs_backfill(eoe_att >= h_train, Q))
    diff = np.abs(y_att - y_true) > 1e-3          # steps where the halt actually changed the reported value
    out["diag"] = dict(window=int(gt.sum()), changed=int((diff & (gt == 1)).sum()), h_train=float(h_train), h_hc=float(h_hc),
                       ub_base=float(ub))
    return out


def main():
    D = load_data()
    res = {}
    for kind in KINDS:
        e = load_estimator(kind, SUFFIX, D)
        res[kind] = {"primary": {}, "confirm": {}}
        for name, seeds in (("primary", PRIMARY), ("confirm", CONFIRM)):
            for s in seeds:
                res[kind][name][str(s)] = one(e, s)
        print(f"[{kind}] done", flush=True)
    path = os.path.join(ROOT, "results", "pa_detector_matched_scale.json")
    json.dump(res, open(path, "w"), indent=1)
    print("[DONE]", path)


if __name__ == "__main__":
    main()
