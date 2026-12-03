# The Single Attack Mirage

Code, results, and manuscript for *The Single Attack Mirage: Multi-Attack Evaluation and Raw Current Fusion for EV Charging Security* (IEEE Transactions on Transportation Electrification submission). Fig. 1 (architecture diagram) was drawn by the authors and is included as paper/figures/final_fdi_arch.png.

The work makes two points. First, a detector's score on one attack instance does not represent typical performance:
replicating a published NARX detector across 30 independently sampled attacks lowers its 84.4% F1 to a 37.3% mean.
Second, adding a small raw-current branch (Fusion-NARX, Fusion-FNN) helps significantly at full-archive scale, is a
null at single-site scale, and scored lower than plain NARX at a matched 169-session scale.

## Layout

| Path | Contents |
|---|---|
| `paper/` | `main.tex` (the IEEE TTE manuscript), `ref.bib` (BibTeX), `figures/`, compiled `main.pdf` |
| `src/` | data preprocessing, models (NARX, FNN, Fusion-NARX, Fusion-FNN, Attention-BiLSTM), trainers, evaluators, detector |
| `scripts/` | sweep driver, latency timing, parameter counts, figure and coverage scripts |
| `results/` | metric logs (`*.txt`, `*.json`), `figures/` (paper figures), `training_curves/`, `training_logs/` |
| `checkpoints/` | trained models; `*_seedN.pt` are the seeded models used by the paper |
| `seed_manifest.txt` | every seed used, and which table it feeds |
| `scripts/pi/`, `results/pi/` | edge deployment study on a Raspberry Pi 4 (Table IV): scripts, raw logs, figures, and `scripts/pi/PI_SETUP_NOTES.md` |

## Build the paper

```
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Reproduce the results

See [`REPRODUCING.md`](REPRODUCING.md) for the exact commands (Table I seed-42 row, the n=30 sweeps, the matched-scale
replication) and [`seed_manifest.txt`](seed_manifest.txt) for the seeds. The processed data are not in the repository;
`REPRODUCING.md` explains how to rebuild them from ACN-Data-Static.
