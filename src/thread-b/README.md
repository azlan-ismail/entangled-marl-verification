# Thread B code: verifying entanglement-coordinated multi-agent policies

Pure NumPy/SciPy (tested with Python 3.13, NumPy 2.5, SciPy 1.18, Matplotlib 3.11). Run every script from this folder; outputs are written to the folder given as the first argument (default: current folder). The committed outputs live in `../../results/thread-b/` and `../../figures/thread-b/`.

| Script | Stage | What it does | Runtime |
|---|---|---|---|
| `pilot_chsh_verification.py` | 1 | CHSH routing pilot: exact vs product-of-marginals vs shared randomness; Werner noise sweep | seconds |
| `queueing_verification.py` | 2 | Two-router/two-server queueing DTMC; designs entangled and best classical strategies at split rate 0.20; verifies overflow risk and long-run wait; noise sweep | ~2 min |
| `verifier.py` | 3 | Vectorised verifier (module); reproduces step-2 numbers exactly | ~0.4 s/policy |
| `train_policies.py` | 3 | Actor-critic training (entangled, shared randomness, independent), then verification of each frozen policy | ~70 s/run; `python train_policies.py trained_results.json 10` runs 30 runs on 2 cores in ~20 min |
| `frontier.py` | 3 | Verified frontiers of designed strategies across split rates 0.05–0.50 | ~30 s |
| `analyze_trained.py` | 3 | Compares trained policies with the frontiers; noise thresholds; figure | ~20 s (reads `trained_results.json` and `frontier.json` from the current folder) |
| `queue_model.py` | 4 | Parametrised DTMC (load, threshold) with exact gradients of wait and overflow in the split probabilities (module) | ~0.6 s/gradient |
| `certify_classical.py` | 4 | Best classical strategy on the true queue: multi-start Frank–Wolfe over the 2,048-vertex local polytope; convexity test | ~25 min for 41 split rates on 2 cores |
| `load_sweep.py` | 4 | Loads 0.6–0.9 × thresholds 15/20/25: designed entangled vs best classical vs product model; noise thresholds | ~25 min on 2 cores |
| `train_loads.py` | 7 | Same training at loads 0.6, 0.7, 0.9 (entangled and shared randomness) | ~12 min per load on 2 cores |
| `analyze_loads.py` | 7 | Compares those policies with the best classical strategy at their own split rate | ~2 min |
| `check_soundness_results.py` | 5 | Numerical checks of the draft soundness results on random small systems | seconds |
| `export_storm_model.py` | 2 | Writes the overflow DTMC in Storm explicit format and re-checks it from file | seconds |

Reproduce step 3:

```bash
python train_policies.py trained_results.json 10
python frontier.py frontier.json
python analyze_trained.py
```

Reproduce step 4:

```bash
python certify_classical.py ../../results/thread-b/classical_true_queue_rho0.8.json 0.8 20 "[0.1, 0.2, 0.3]"   # list of split rates
python load_sweep.py ../../results/thread-b/load_sweep.json
```

Check with Storm:

```bash
python export_storm_model.py .
storm --explicit overflow_model.tra overflow_model.lab --prop 'P=? [F<=200 "overflow"]'   # expect 0.484
```
