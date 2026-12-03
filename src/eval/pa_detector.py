"""
Prevalence-aware IF-CUSUM (PA-IF-CUSUM): a detector built from the two defects diagnosed in the matched-scale
replication (paper Section V-E2), with no tuned parameters.

Diagnosed defects of the existing low-prevalence fallback (tune_h -> static threshold, persistence rule q=5):

  1. CALIBRATION SOURCE. The fallback threshold Q3 + 5*IQR is computed from the clean error of the TRAINING fit
     slice, which the network has fit, so it is too low (NARX 0.0727 vs 0.1145 on held-out error) and the
     detector floods false alarms. Fix: compute the same quartile statistic from a HELD-OUT clean slice
     (the last 15% of the training-file windows, which the network never trained or early-stopped on). This
     uses only clean training-file data, so it is deployable (unlike the base paper's rule as reimplemented,
     which takes its bound from the clean error of the estimation set itself).

  2. PERSISTENCE LAG. A sliding "q consecutive spikes" rule flags a step only after q-1 spikes have already
     been seen, so the first q-1 = 4 steps of every detected attack are always missed. For a 40-step halt this
     caps recall at 36/40 = 90%. Fix: once a run of >= q consecutive spikes is confirmed, label the WHOLE run
     (retroactive run labeling). False alarms are unchanged, because a run is only labeled if it was confirmed.

Regime switch (unchanged from the paper): if the validation slice's attack prevalence is >= 5% the existing
adaptive IF-CUSUM search is used as-is, so full-archive results are untouched by construction.

The IF stage is dropped in the low-prevalence branch because the ablation in Section V-E2 showed it never vetoes a
persistence-confirmed detection there.
"""
import numpy as np

from src.eval.detector_pipeline import MIN_PREVALENCE_FOR_SEARCH


def runs_backfill(spikes: np.ndarray, q: int = 5) -> np.ndarray:
    """Label every step of every run of >= q consecutive True values (retroactive run labeling)."""
    s = np.asarray(spikes, dtype=bool)
    out = np.zeros(len(s), dtype=int)
    i, n = 0, len(s)
    while i < n:
        if s[i]:
            j = i
            while j < n and s[j]:
                j += 1
            if j - i >= q:
                out[i:j] = 1
            i = j
        else:
            i += 1
    return out


def persistence(spikes: np.ndarray, q: int = 5) -> np.ndarray:
    """The existing sliding rule: flag step t only if steps t-q+1..t are all spikes."""
    s = np.asarray(spikes, dtype=bool)
    out = np.zeros(len(s), dtype=int)
    for t in range(q - 1, len(s)):
        if s[t - q + 1: t + 1].all():
            out[t] = 1
    return out


def iqr_threshold(clean_eoe: np.ndarray, mult: float = 5.0) -> float:
    q1, q3 = np.percentile(clean_eoe, 25), np.percentile(clean_eoe, 75)
    return float(q3 + mult * (q3 - q1))


def heldout_clean_eoe(eoe_train_all: np.ndarray, frac: float = 0.15) -> np.ndarray:
    """Clean error of the last `frac` of the training-file windows (the network's untouched test split)."""
    n = len(eoe_train_all)
    return eoe_train_all[n - int(n * frac):]


def pa_low_prevalence(eoe_att: np.ndarray, eoe_train_all: np.ndarray, q: int = 5):
    """Low-prevalence branch of PA-IF-CUSUM: held-out threshold + run-level persistence labeling."""
    h = iqr_threshold(heldout_clean_eoe(eoe_train_all))
    return runs_backfill(eoe_att >= h, q), h


def is_low_prevalence(gt_val: np.ndarray) -> bool:
    return (np.sum(gt_val) / max(1, len(gt_val))) < MIN_PREVALENCE_FOR_SEARCH
