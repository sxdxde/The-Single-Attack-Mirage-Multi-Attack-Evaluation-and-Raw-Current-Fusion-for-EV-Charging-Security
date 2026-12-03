"""Save the exact session lists (train / estimation) of the 169-session matched-scale subset."""
import os, hashlib
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "data", "processed")
out = {}
for k, f in (("train", "acn_train_clean_paperwindow.csv"), ("estim", "acn_estim_clean_paperwindow.csv")):
    d = pd.read_csv(os.path.join(P, f), usecols=["sessionID", "siteID"])
    out[k] = list(dict.fromkeys(d["sessionID"]))
    h = hashlib.sha256(open(os.path.join(P, f), "rb").read()).hexdigest()[:16]
    print(f"{k}: {len(out[k])} sessions, {len(d)} rows, file sha256[:16]={h}")
    out[k + "_hash"] = h
with open(os.path.join(ROOT, "results", "matched_scale_sessions.txt"), "w") as fh:
    fh.write("# 169-session caltech matched-scale subset (paper Table VI). Session ID = raw ACN file stem.\n")
    fh.write("# Selected by preprocess_static.py: PREPROCESS_SITE=caltech PREPROCESS_MAX_SESSIONS=169 (rng seed 42), then 70/30 session split (rng seed 42).\n")
    for k in ("train", "estim"):
        fh.write(f"# {k}: {len(out[k])} sessions, data file sha256[:16]={out[k+'_hash']}\n")
        fh.write("\n".join(f"{k}\t{s}" for s in out[k]) + "\n")
