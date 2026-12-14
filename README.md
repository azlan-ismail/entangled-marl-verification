# Correlation-preserving verification of entanglement-coordinated multi-agent policies

Code, model files and results for the paper *Correlation-Preserving Verification of Entanglement-Coordinated Multi-Agent Policies* (Azlan Ismail, Universiti Teknologi MARA).

Agents that share an entangled state choose correlated joint actions. The method extracts the exact joint action distribution from the shared state, composes it with the environment into a discrete-time Markov chain, and verifies bounded reachability and long-run average cost. The per-agent model, which multiplies the agents' marginals, is computed alongside for comparison.

## Requirements

Python 3.11 or later with NumPy, SciPy and Matplotlib (see `requirements.txt`). PRISM 4.11 and Storm 2.0 are needed only for the cross-check of the model files.

```bash
python -m pip install -r requirements.txt
```

## Layout

```
src/thread-b/          experiment scripts (run each one from this folder)
src/thread-b/tool/     qmav, the reusable verification tool, with tests and PRISM/Storm export
results/thread-b/      result files behind the paper's tables and figures
results/thread-b/prism_models/, storm_models/   the fourteen exported chains, property files, run scripts
paper_figures/         make_figures.py, which draws Figs. 1 to 4 of the paper
.github/workflows/     GitHub Actions job that re-checks the exported chains with PRISM and Storm
```

## Reproducing the paper

Run the scripts from `src/thread-b/` (or `src/thread-b/tool/` for the tool). Runtimes are on two processor cores.

| Paper item | Script | Output in `results/thread-b/` | Runtime |
|---|---|---|---|
| Coordination game table and Fig. 1 (noise) | `pilot_chsh_verification.py OUTDIR` | `pilot_results.json` | seconds |
| Queueing system at load 0.8 (designed strategies) and Fig. 2 | `queueing_verification.py OUTDIR` | `queueing_results.json`, `overflow_model.tra/.lab` | ~2 min |
| Frontiers over splitting rates | `frontier.py frontier.json` | `frontier.json` | ~30 s |
| Trained policies at load 0.8 and Fig. 3 | `train_policies.py trained_results.json 10`, then `analyze_trained.py` | `trained_results.json`, `trained_analysis.json` | ~20 min |
| Trained policies at loads 0.6, 0.7, 0.9 | `train_loads.py OUT.json 10 RHO`, then `analyze_loads.py OUT.json 0.6 0.7 0.9` | `trained_results_rho*.json`, `trained_loads_analysis.json` | ~12 min per load |
| Best classical strategy found (appendix) | `certify_classical.py OUT.json 0.8 20 "RATES"`, with the 41 rates given below the table | `classical_true_queue_rho0.8.json` | under an hour |
| Loads 0.6 to 0.9 and thresholds 15, 20, 25; Fig. 4 | `load_sweep.py load_sweep.json` | `load_sweep.json` | ~25 min |
| Benefit at four splitting rates | `splitting_rate_sweep.py OUT.json` | `splitting_rate_sweep.json` | not timed |
| One-shot visibility threshold | `design_objective_threshold.py > OUT.json` | `design_objective_threshold.json` | seconds |
| Comparison with the continuous-time model | `compare_with_continuous_model.py OUT.json` | `continuous_model_comparison.json` | a few minutes |
| Two to five agents and extraction cost; Fig. 5 | `tool/multi_agent_scaling.py OUT.json`, then `tool/plot_scaling.py OUT.json fig5_multi_agent` | `multi_agent_scaling.json` | ~70 s |
| Numerical checks of the soundness results | `check_soundness_results.py`, `check_strengthened_soundness_results.py`, `check_proposition4_assumptions.py`, `check_proposition5_*.py`, `independent_check_definitions_and_proofs.py` | `soundness_check_output.txt`, `strengthened_soundness_results.json`, `proposition*`, `independent_check_definitions_and_proofs.txt` | seconds to minutes |

The appendix search runs at the 41 splitting rates of the stored file: the 11 rates from 0.10 to 0.35 in steps of 0.025, plus the splitting rates of the 30 trained policies in `trained_analysis.json`, rounded to six decimals. This command reproduces `classical_true_queue_rho0.8.json`:

```bash
python certify_classical.py classical_true_queue_rho0.8.json 0.8 20 "[0.1, 0.11531, 0.116123, 0.116457, 0.122553, 0.125, 0.12653, 0.130264, 0.137412, 0.15, 0.175, 0.190914, 0.195783, 0.196166, 0.197108, 0.2, 0.200158, 0.20187, 0.203249, 0.207508, 0.218333, 0.225, 0.228164, 0.235053, 0.236901, 0.237333, 0.237375, 0.237473, 0.237524, 0.237604, 0.237639, 0.237763, 0.242315, 0.242525, 0.242818, 0.243878, 0.25, 0.275, 0.3, 0.325, 0.35]"
```

Without the list, the script runs only the 11 grid rates. For a quick smoke test, pass a short list such as `"[0.1, 0.2, 0.3]"`, which does not reproduce the stored file.

`trained_analysis.json` compares each trained policy with a rough classical estimate: the designed classical strategy of `frontier.json`, computed every 0.025 in splitting rate and interpolated linearly in between. Against that estimate, 3 shared-randomness and 6 independent policies show a lower mean wait and overflow probability (`runs_beating_classical_frontier_wait` and `_P1`). The paper instead compares with the best classical strategy found by the Frank-Wolfe search in `certify_classical.py` at each policy's own splitting rate (appendix). Against that, none of the 20 classically trained policies is better in either measure, while all 10 entangled policies are.

The script headers name the formal results by the numbering of an earlier draft (for example, "Proposition 5" is the error bound, which the paper states as a corollary).

Figures 1 to 4, from the repository root:

```bash
mkdir -p figures
python paper_figures/make_figures.py src/thread-b results/thread-b
```

## Tests and cross-checks

```bash
cd src/thread-b/tool
python test_qmav.py        # should end with ALL PASS
```

The fourteen chains in `results/thread-b/prism_models` and `storm_models` reproduce the tool's values in PRISM and Storm to within 1e-6. Run `sh run_all.sh` in either folder, or `python tool/prism_check.py` and `python tool/storm_check.py` (see `src/thread-b/tool/README.md`). The workflow in `.github/workflows/model-check.yml` runs the same check on GitHub Actions.

Training uses fixed seeds, but values from a rerun can differ from the stored files in the last digits because of library versions.

## Licence

MIT, see `LICENSE`.
