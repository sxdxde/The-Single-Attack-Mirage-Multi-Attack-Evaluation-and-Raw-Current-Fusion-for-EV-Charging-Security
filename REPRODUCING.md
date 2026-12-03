# Reproducing the paper's tables and figures

Companion to the manuscript *The Single Attack Mirage: Multi-Attack Evaluation and Raw Current Fusion for EV Charging Security* (`paper/main.tex`).

## Layout

| Path | Contents |
|---|---|
| `src/data/` | ACN-Data-Static preprocessing (`preprocess_static.py`), windowing (`dataset.py`) |
| `src/models/` | `narx.py`, `fnn.py`, `fusion_narx.py`, `fusion_fnn.py`, `attention_bilstm.py`, `lstm_classifier.py` |
| `src/train/` | one trainer per model; all take `--seed N --ckpt-suffix _seedN [--data-suffix ...]` |
| `src/eval/` | evaluators, the shared two-stage detector (`detector_pipeline.py`), figure scripts |
| `scripts/` | sweep driver, latency timing, distribution plots, sync helpers |
| `results/` | metric logs (`*.txt`), figures (`results/figures/`) |
| `checkpoints/` | trained weights. `*_best_seedN.pt` (and `*_best_caltechfull_seedN.pt` for the single-site scale) are the seeded models used by the paper, with matching scalers. The unsuffixed `narx_best.pt` is a legacy model that predates the windowing fix and is not used by any table |
| `seed_manifest.txt` | every seed used, and which table each seed set feeds |

## Quick verification (no data needed)

```
python scripts/count_parameters.py   # NARX 181, FNN 161, Fusion-NARX 221, Fusion-FNN 201, Attention-BiLSTM 538,625
```

The seeded checkpoints for Tables I and II are included, so once the processed
data exist (next section) the seed-42 row can be re-scored without retraining.

## Environment

Python 3.10, PyTorch 2.4.1 (CUDA 11.8), scikit-learn, scipy, pandas, numpy,
matplotlib (see `requirements.txt`). Latency and training were run on an NVIDIA
A100-PCIE-40GB that was shared with other jobs.

## Data

Download ACN-Data-Static (three sites: caltech, jpl, office_01) into
`data/ACN-Data-Static/`, then:

```
python src/data/preprocess_static.py                       # full archive  -> data/processed/acn_{train,estim}_clean.csv
```

The single-site (caltech, full history) and 169-session matched-scale subsets are
produced with the `PREPROCESS_*` environment variables read by
`preprocess_static.py` (`PREPROCESS_SITE`, `PREPROCESS_MAX_SESSIONS`,
`PREPROCESS_OUT_SUFFIX`); the matched-scale subset used for Table III is
`PREPROCESS_SITE=caltech PREPROCESS_MAX_SESSIONS=169` with suffix `_paperwindow`.

## Table I, seed-42 row

```
python -m src.train.train              --seed 42 --ckpt-suffix _seed42
python -m src.train.train_fusion_narx  --seed 42 --ckpt-suffix _seed42
python -m src.train.train_fnn          --seed 42 --ckpt-suffix _seed42
python -m src.train.train_fusion_fnn   --seed 42 --ckpt-suffix _seed42
python -m src.eval.eval_multiseed_fullscale --seeds 42 --include-fusion-fnn
```

Expected F1: NARX 96.87, Fusion-NARX 97.04, FNN 96.92, Fusion-FNN 97.12 (percent).
Note the evaluator overwrites `results/multiseed_fullscale_metrics.txt`; copy the
n=30 report aside first.

## Table II, n=30 sweep (both scales)

```
python scripts/run_fusion_fnn_sweep.py            # trains seeds 42..71 and evaluates, both scales
# or, by hand, for s in 42..71: the four train commands above, then
python -m src.eval.eval_multiseed_fullscale --include-fusion-fnn                              # full archive
python -m src.eval.eval_multiseed_fullscale --include-fusion-fnn --data-suffix _caltechfull   # single site
```

Outputs: `results/multiseed_fullscale_metrics.txt`, `results/multiseed_fullscale_metrics_caltechfull.txt`
(the per-seed F1 lines in these files are the raw draws behind Fig. 3).

## Table III, matched-scale replication (30 attack positions)

```
PREPROCESS_SITE=caltech PREPROCESS_MAX_SESSIONS=169 python src/data/preprocess_static.py
python -m src.train.train              --data-suffix _paperwindow
python -m src.train.train_fusion_narx  --data-suffix _paperwindow
python -m src.eval.eval_paper_full_comparison --n-seeds 30
python -m src.eval.diagnose_ifgate_fallback  --n-seeds 30     # IF-gate ablation and threshold-source diagnostic
```

## Table III extension (seed-42 NARX / Fusion-NARX / Fusion-FNN)

```
for M in train train_fusion_narx train_fusion_fnn; do
  python -m src.train.$M --data-suffix _paperwindow --seed 42 --ckpt-suffix _matched_seed42
done
python scripts/save_matched_split.py                      # session lists -> results/matched_scale_sessions.txt
python -m src.eval.eval_matched_scale --suffix _matched_seed42 --tag matched_seed42
python -m src.eval.stats_matched_scale                    # paired t / Wilcoxon, Holm, Cohen's d_z
python scripts/coverage_check_subset.py                   # raw-telemetry coverage of the 169-session subset
```

Sanity check of the harness: `python -m src.eval.eval_matched_scale --suffix _paperwindow --kinds narx,fusion_narx --seeds 44,48`
reproduces the original Table III per-seed values (NARX Base IQR 91.14 / 0.00).

## Paper build and figure regeneration

```
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main   # references come from paper/ref.bib
python -m src.eval.export_figure_data        # on the compute machine: seed-42 arrays -> results/figures/figure_data_seed42.npz
python scripts/plot_paper_figures.py         # confusion / normal-operation / threshold figures at 7.1 in width, fonts >= 7 pt
```

Plain FNN at the matched scale (not used in the paper text): `python -m src.train.train_fnn --data-suffix _paperwindow --seed 42 --ckpt-suffix _matched_seed42`,
then `python -m src.eval.eval_matched_scale --suffix _matched_seed42 --kinds fnn --tag matched_seed42_fnn` and `python -m src.eval.stats_matched_scale_fnn`.

## Figures

```
python -m src.eval.generate_paper_figures --ckpt-suffix _seed42   # seed-42 figure data (threshold plot, Fig. 2)
python scripts/plot_distribution_figures.py                       # Figs. 3-4 from the logged per-seed F1
python -m src.eval.eval_prevalence_sweep                          # prevalence sweep
python scripts/phase6_timing.py                                   # latency, Table IV test B (TIMING_REPEATS=15)
```

## Edge deployment on a Raspberry Pi 4 (the edge table and the delay figure of `main.tex`)

A replay of recorded data on a Raspberry Pi 4 (numpy only). Hardware, network, run commands, file inventory, checksums, and
limitations are in `scripts/pi/PI_SETUP_NOTES.md`. In short:

```
python scripts/pi/export_for_pi.py            # needs data/processed/acn_*_clean_paperwindow.csv; writes results/pi/export/
python scripts/pi/export_fusion_for_pi.py     # Test E; needs the three raw files in data/raw_subset/; writes results/pi/export_e/
# copy scripts/pi/pi_*.py and the .npz files to ~/proj on the Pi, then there: pi_tests.py A | B | C 20, pi_testE.py
python scripts/pi/run_testD.py --positions 0 12 6
python scripts/pi/analyze_tests.py C; python scripts/pi/analyze_tests.py D; python scripts/pi/make_pi_figures.py
```

