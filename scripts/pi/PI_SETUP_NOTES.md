# Edge deployment on a Raspberry Pi 4: setup notes

This is a **replay of recorded data**, not hardware in the loop. It shows feasibility and delay on edge hardware.
The statistical evidence of the paper stays with the 30 attack and 30 seed results.

## Hardware, OS, software (as measured)

| Item | Value |
|---|---|
| Board | Raspberry Pi 4 Model B Rev 1.5, 3,796 MB RAM |
| OS | Debian GNU/Linux 13 (trixie), 64 bit (aarch64), Raspberry Pi OS |
| Python / numpy / scipy | 3.13.5 / 2.2.4 / 1.15.3 (apt). No PyTorch. |
| CPU governor | `ondemand`, 600 to 1800 MHz. Timing tests ran at 1800 MHz. |
| Link | Mac WiFi hotspot. Mac 192.168.2.1, Pi 192.168.2.49. The Pi had WiFi only (eth0 down). The earlier Ethernet plan was dropped. |
| WiFi power save | off, confirmed with `/usr/sbin/iw dev wlan0 get power_save` (`Power save: off`). `iw` is in `/usr/sbin`, which is not on the PATH of a non login ssh shell. |
| Pi clock | 4.99 s behind the Mac (measured from the health stream), although `timedatectl` reported NTP synchronised. Test D latency is therefore a **round trip time on the Mac clock**, not a one way time. |
| Throttling | `vcgencmd get_throttled` was `0x0` before and after every run that is reported. No run was discarded. |

## Fixed before any test

* Model: plain FNN, matched scale checkpoint `fnn_best_matched_seed42.pt` (161 parameters). Tag `detector-published-v1`.
* Detector: Base IQR rule with q=5 persistence. Bound UB = 0.14210381358861923 (LB = -0.1148153617978096, never reached),
  from the clean error of the 2,822 sample held out estimation set, k=5, the Table III rule (`iqr_evaluate`).
* Test data: the 2,822 windowed estimation samples; attack positions are seeds 42 to 71 only
  (`inject_single_halt_attack_proportional`, halt length 40). Reserved seeds 200 to 229 were never touched.
* Persistence convention: identical to `sliding_window_declare` (flag at t iff spikes t-4..t all true; the run counter is global and not reset at session boundaries).
* The Test C prediction (flag at onset + 4, 0.20 s at 20 steps/s) was written to `results/pi/test_c_prediction.txt` before any Test C run.
  The window design is in `results/pi/test_c_prediction_addendum.txt`.

## Files

| Where | What |
|---|---|
| `scripts/pi/export_for_pi.py` | Phase 1 export (FNN, 30 attacks, laptop reference). Needs `data/processed/acn_*_clean_paperwindow.csv`. Also checks FNN Base IQR mean F1 = 38.72% against Table III. |
| `scripts/pi/export_fusion_for_pi.py` | Test E export (Fusion-FNN, raw current of the bins). Needs the three raw session files in `data/raw_subset/`. |
| `scripts/pi/pi_detector.py`, `pi_replay.py`, `pi_monitor.py`, `pi_unit_test.py`, `pi_tests.py` | Pi side (numpy only): detector, replay, health snapshots, Tests A, B, C |
| `scripts/pi/pi_fusion.py`, `pi_testE.py` | Pi side: Fusion-FNN with the Modality B feature step, Test E |
| `scripts/pi/pi_receiver.py`, `proto.py` | Pi side: Test D receiver and wire format |
| `scripts/pi/evse_sender.py`, `attacker_proxy.py`, `run_testD.py` | Mac side: Test D sender, tampering proxy, orchestrator |
| `scripts/pi/dashboard_server.py`, `dashboard.html`, `pi_health.py` | Mac dashboard (port 8765) and the Pi health reporter that feeds it by UDP |
| `scripts/pi/pi_dashboard.py`, `pi_status.py`, `start_pi_dashboard.sh`, `stop_pi_dashboard.sh` | Dashboard that runs on the Pi (port 8080, standard library only). `pi_status.py` also forwards detector events to the Mac dashboard (UDP 9100). |
| `scripts/pi/pi_replay_fusion.py`, `demo_sequence.sh` | Fusion-FNN replay for the dashboards, and the photo run (seed 49, first 200 steps, 0.6 steps/s) |
| `results/pi/export_e/fusion_bound.npz` | Base IQR bound of Fusion-FNN (UB = 0.12476) from its clean held out error, Table III rule. It reproduces the Table III Fus.-FNN Base IQR mean F1 of 35.60%. Used only by the dashboard demo. |
| `results/pi/demo5/` | Log and per step data of the photo run (plain FNN only; see below) |
| `scripts/pi/analyze_tests.py`, `make_pi_figures.py` | Analysis, figures and Table IV |
| `results/pi/export/`, `results/pi/export_e/` | The `.npz` files that were copied to the Pi (SHA-256 below) |
| `results/pi/testA_*.json`, `testB_*`, `testC*`, `testD*`, `testE_*` | Raw logs: per step CSVs (Tests C and D), latency arrays in ns (`*.npy`), JSON summaries |
| `results/pi/health/` | Pi health CSV from the dashboard (temperature, throttle flag, frequency, load per core, RAM) |
| `results/pi/figures/` | `fig_pi_delay`, `fig_pi_testD_timeline`, `fig_pi_health` |
| `results/pi/aborted_fullstream/` | First Test C and D attempt (full 2,822 step streams), stopped at 4 of 30 positions on request. Not used for any result. |
| `data/raw_subset/` | The three raw 4 s session files used by Test E (public ACN-Data) |

SHA-256 of the exported files:

```
221bca8ea356dafaba7cdd80469876e31cdc8ddc8ed058f214ff12c72763b488  model_fnn_s42.npz
d49db4f8d0e58ac7aa868cdbfe6fffb850934461daca0b8d279a4171db20474f  test_data.npz
c717dbe2bc86b4cc17f59fb6d2e1320af713269fd510037785ce89b92fc21837  reference_outputs.npz
59b438cb991498e53a53dec62113f620f2aff795acb45759db7ccf768cd24eac  model_fusion_fnn_s42.npz
d476a27519d1c79343e448e63329861bb67745b9380704d4e67d5f036d75a01d  test_data_e.npz
72faa2a47868c596e59dca76b13e7e822f548123e77b564931e11a8b333f4c95  reference_e.npz
```

## How to run

Copy `scripts/pi/*` (Pi side files) and the `.npz` files to `~/proj` on the Pi. Then, on the Pi:

```
python3 pi_unit_test.py          # first 100 clean rows must match the laptop
python3 pi_tests.py A            # equivalence, 31 streams
python3 pi_tests.py B            # latency, 3 x 10,000 passes after 1,000 warm up
python3 pi_tests.py C 20         # 60 step windows [onset-10, onset+50) at 20 steps/s (6,000x compression)
python3 pi_testE.py              # Fusion-FNN raw current cost (needs the Test E .npz files)
```

Test D (Mac side; the receiver is started on the Pi by the orchestrator):

```
python3 scripts/pi/dashboard_server.py &                     # optional live dashboard, http://127.0.0.1:8765
python3 scripts/pi/run_testD.py --positions 0 12 6           # seeds 42 (detected), 54 (idle), 48 (changed, below bound)
python3 scripts/pi/analyze_tests.py C ; python3 scripts/pi/analyze_tests.py D ; python3 scripts/pi/make_pi_figures.py
```

The three Test D positions were chosen by a rule fixed before running: the lowest seed in each category of Test C.

Pi side dashboard: `./start_pi_dashboard.sh` and `./stop_pi_dashboard.sh`, then open `http://localhost:8080` on the Pi
or `http://192.168.2.49:8080` from the Mac. Detector status is opt in (`pi_replay.py --stream attack:0 --window --rate 20 --status`).

## Dashboard demo (pictures)

A visual replay, not a timing test and not a result of the paper. Seed 49 is the only attack whose window lies inside the 200
samples that have raw current, so it is the only one both models can show. The first 200 steps of the stream are replayed at
0.6 steps/s (333 s; one step is a 5 min report, so the time compression is 180 times). The Pi dashboard (`http://192.168.2.49:8080`)
and the Mac dashboard (`python3 scripts/pi/dashboard_server.py`, `http://127.0.0.1:8765`) show the whole run: EoE against the IQR bound,
the attacked window, flags, reported value against the true value and the model estimate, the alarm, the detection delay,
and 6 minutes of Pi health (temperature, throttle flag, frequency, load per core, RAM).

```
./start_pi_dashboard.sh                       # on the Pi
python3 scripts/pi/dashboard_server.py        # on the Mac; the Pi health feed: python3 pi_health.py --host <Mac IP> --port 9101
./demo_sequence.sh                            # on the Pi: plain FNN, hold, then Fusion-FNN (get_throttled logged before and after each)
```

Recorded: the plain FNN run (`results/pi/demo5/`): throttle 0x0 before and after, 18 flags (all inside the halt, none outside), first flag at
step 122 (delay 4 steps, 20 min of recorded time). The slow Fusion-FNN run was **not** run; only a fast dry run (40 steps/s) was made, with the same result
(first flag at step 122, 18 flags). The Pi health stream of the session is in `results/pi/health/`.

## Rules that protect the timing

* **Never run the Pi dashboard during Test B or E.** `pi_tests.py B` and `pi_testE.py` refuse to start while it runs, and `start_pi_dashboard.sh` refuses while B or E runs.
* Do not run `pi_health.py` (the Mac feed) during Test C. It was off during Tests B, C and E.
* The detector status feed is off by default, so Tests A to E never publish.
* GC is off inside the timed loops of Tests B and E only.

## Known limitations and deviations

* Test B used 3 x 10,000 timed passes after 1,000 warm up (a larger run than the 3 x 2,000 after 500 that was suggested later). Its p95 and p99 moved between repeats; the median is stable.
* Tests C and D replayed a 60 step window around each onset, not the full stream. The run counter starts at zero at the window start. All 30 window flag arrays equal the laptop reference.
* Test D covers three positions and 180 messages, so its p99 is rough.
* Test D ran over WiFi, so its latency includes WiFi jitter (RTT median 6.9 ms, max 55 ms).
* Test E: 200 samples (the first 200 of the 2,822, three sessions), raw current from stored files, not a live sampler. Feature cost depends on the bin length (56 to 77 samples here). The plain FNN step has no persistence update.
* The Test C CSVs contain values written as `np.float64(...)` (numpy 2 repr); `analyze_tests.py` parses them. The writer was fixed afterwards.
* The Pi was warm (60 to 71 °C) during the runs. The throttle flag stayed `0x0`.
