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
| Best classical strategy found (appendix) | `certify_classical.py OUT.json 0.8 20 "[0.1, 0.2, 0.3]"` | `classical_true_queue_rho0.8.json` | ~25 min |
| Loads 0.6 to 0.9 and thresholds 15, 20, 25; Fig. 4 | `load_sweep.py load_sweep.json` | `load_sweep.json` | ~25 min |
| Benefit at four splitting rates | `splitting_rate_sweep.py OUT.json` | `splitting_rate_sweep.json` | not timed |
| One-shot visibility threshold | `design_objective_threshold.py > OUT.json` | `design_objective_threshold.json` | seconds |
| Comparison with the continuous-time model | `compare_with_continuous_model.py OUT.json` | `continuous_model_comparison.json` | a few minutes |
| Two to five agents and extraction cost; Fig. 5 | `tool/multi_agent_scaling.py OUT.json`, then `tool/plot_scaling.py OUT.json fig5_multi_agent` | `multi_agent_scaling.json` | ~70 s |
| Numerical checks of the soundness results | `check_soundness_results.py`, `check_strengthened_soundness_results.py`, `check_proposition4_assumptions.py`, `check_proposition5_*.py`, `independent_check_definitions_and_proofs.py` | `soundness_check_output.txt`, `strengthened_soundness_results.json`, `proposition*`, `independent_check_definitions_and_proofs.txt` | seconds to minutes |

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
