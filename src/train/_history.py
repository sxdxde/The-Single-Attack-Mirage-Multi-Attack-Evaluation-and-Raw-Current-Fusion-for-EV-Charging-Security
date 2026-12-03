"""Write per-epoch train/val loss to results/training_curves/<name>.csv (one row per epoch)."""
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def save_history(name: str, rows):
    out_dir = os.path.join(ROOT, "results", "training_curves")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_loss"])
        w.writerows(rows)
    print(f"[DONE] Per-epoch loss history -> {path}")
