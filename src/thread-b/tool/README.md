# qmav: verification of entanglement-coordinated multi-agent policies

A small Python tool (NumPy and SciPy only) that verifies joint policies of agents sharing an entangled state, without dropping the correlation between agents.

| File | Purpose |
|---|---|
| `qmav.py` | The tool: joint-policy extraction for n agents, per-agent (product) model, DTMC construction, bounded reachability, Storm export, noise models |
| `envs.py` | Two environments: the backlog coordination game (2 or more agents) and the two-router queue |
| `test_qmav.py` | Regression tests against the values in the paper |
| `multi_agent_scaling.py` | Study with 2 to 5 agents and extraction cost up to 10 agents |
| `export_prism_models.py` | Writes 14 models in PRISM's explicit format, property files, and `run_all.sh` / `run_all.bat` |
| `prism_check.py` | Runs PRISM on those models and compares the values |
| `export_models.py` | Writes the same 14 models in Storm's explicit format |
| `storm_check.py` | Runs Storm on those models and compares the values |
| `plot_scaling.py` | Figure for the multi-agent study |

## Use

```python
import envs, qmav

env  = envs.BacklogGame(3)                                   # three agents
rho  = qmav.local_depolarise(qmav.ghz_state(3), 0.05)        # shared state with noise
pi   = qmav.extract_joint_policy(rho, envs.game_measurements(3), env.inputs)
P, states, labels = qmav.build_dtmc(env, pi)
print(qmav.bounded_reachability(P, labels["overload"], 20))                   # exact joint policy
Pp, _, lp = qmav.build_dtmc(env, qmav.product_model(pi))
print(qmav.bounded_reachability(Pp, lp["overload"], 20))                      # per-agent model
```

A new environment implements four methods: `initial_state`, `observation_dist`, `transition`, `labels` (see `qmav.Environment`).

## Run

```bash
python test_qmav.py                                             # should end with ALL PASS
python multi_agent_scaling.py ../../../results/thread-b/multi_agent_scaling.json   # about 70 s
python export_models.py ../../../results/thread-b/storm_models
```

## Check with PRISM (preferred)

Run on GitHub Actions on 2026-11-24 with PRISM 4.11: **14 of 14 models match** our solver (see `.github/workflows/model-check.yml`; the workflow reruns on every change to the tool or the models, and can be started by hand from the repository's Actions tab).

```bash
python export_prism_models.py ../../../results/thread-b/prism_models     # already done; files are committed
```

In the `prism_models` folder, with PRISM and Java installed (https://www.prismmodelchecker.org):

```bash
sh run_all.sh            # macOS / Linux; set PRISM=/path/to/prism/bin/prism if prism is not on the PATH
run_all.bat              # Windows;       set PRISM=C:\path\to\prism\bin\prism.bat first if needed
```

Each model prints its expected value followed by PRISM's `Result:` line. One model by hand:

```bash
prism -importtrans queue_load08_exact.tra -importlabels queue_load08_exact.lab -dtmc overflow200.props
# expected 0.4840176906
```

With Python available, `python prism_check.py ../../../results/thread-b/prism_models --prism /path/to/bin/prism` prints PASS or FAIL per model.

## Check with Storm

Run on GitHub Actions on 2026-11-24 with Storm 2.0.0 (Docker image `movesrwth/storm:stable`): **14 of 14 models match** our solver.

With Storm installed (https://www.stormchecker.org):

```bash
python storm_check.py ../../../results/thread-b/storm_models
```

or for one model by hand:

```bash
storm --explicit queue_load08_exact.tra queue_load08_exact.lab --prop 'P=? [ F<=200 "overflow" ]'
# expected 0.4840176906
```

Without Python (for example inside Storm's Docker container), run `sh run_all.sh` in the `storm_models` folder; it prints Storm's result next to the expected value for each model.

`storm_check.py` prints PASS or FAIL per model and `ALL PASS` at the end. If Storm's command differs on your machine (for example inside a container), pass it with `--storm "..."`.

## Scope

- Agents hold one qubit each and use projective measurements chosen by their own observation.
- A fresh shared state is consumed at every step and agents keep no memory (Proposition 1 of the paper).
- Exact extraction stores the full density matrix, so cost grows roughly ninefold per added agent (about 1 minute for 10 agents).
