# Computing Network Scheduling Simulator

A reproducible SimPy environment for one-stage global task scheduling across
heterogeneous compute centers. The frozen Minimal v3 model includes center
network delay, node slowdown, natural queues, and SLO deadlines. It intentionally
does not include batch processing, bandwidth, loss, or jitter.

## Environment

Python 3.11+ is required.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

## RR reference knee

```bash
python -m src.experiments.capacity_scan --config configs/base.yaml
```

This writes `outputs/rr_reference_scan/lambda_ref_rr.json`. The value is the
Round Robin reference knee (`lambda_ref_rr`), not the heterogeneous cluster's
physical saturation capacity.

## Scenario comparison

```bash
python -m src.experiments.compare_policies \
  --config configs/base.yaml \
  --lambda-ref-rr 180 \
  --load-ratio 0.8 \
  --scenario combined
```

Supported scenarios are `static`, `network`, `compute`, and `combined`. Every
policy in a comparison replays identical workload/network/compute traces. The
actual arrival rate is asserted to equal `lambda_ref_rr * load_ratio`.

## Formal v1

```bash
python -m src.experiments.formal_v1 --config configs/base.yaml
```

Formal v1 trains DDQN on independent episode traces spanning four load ratios
and four scenarios, evaluates all four policies over the requested scenario-load
matrix, runs the Maximum Sustainable Load sweep, and writes
`outputs/formal_v1/experiment_report.md`.

The earlier `outputs/smoke_compare*` directories use intentionally tiny load and
are code-path smoke tests only; they are not performance evidence.

## Current Research Status

The formal scheduler combines a frozen Static-260 Global PPO policy, a backlog
gate applied at inference, and fixed local batch reordering. The
[research status](docs/CURRENT_RESEARCH_STATUS.md) summarizes the evidence and
open questions.

- [Final paper comparison](outputs/final_paper_baseline_comparison/report.md)
  covers 320 Combined runs with Greedy, BA-Greedy, A2C and BAC-PPO.
  Here BAC-PPO means PPO-Gate-144 with local reordering and backlog gating.
  Rebuild the tables and Figures 4–5 with
  `python -m src.experiments.final_paper_baseline_comparison --summarize`.
- [Dynamic training with heterogeneous batching](outputs/dynamic_batch_efficiency_comparison/report.md)
  compares BAC-PPO, DQN, A2C and BatchAwareGreedy across 12 test conditions.
  The study trained nine models from scratch and evaluated PPO gating separately.
  Rebuild the report with `python -m src.experiments.dynamic_batch_efficiency_comparison --summarize`.
- [Batch efficiency sensitivity](outputs/batch_efficiency/report.md) compares
  six policies across 11 synthetic speedup profiles and four arrival rates.
  The [overview](outputs/batch_efficiency/efficiency_overview.png) shows paired
  differences in on-time throughput. Rebuild the tables from the 7,040 saved
  episode summaries with `python -m src.experiments.batch_efficiency --summarize`.
- [Formal Combined benchmark](outputs/global_ppo_final_combined_load_benchmark/report.md)
  covers four arrival rates and records the 300 tasks/s failure boundary.
- [Static versus dynamic training](outputs/global_ppo_dynamic_response/report.md)
  compares frozen training replicas across four test scenarios and probes routing
  responses to network and compute changes.
- [Checkpoint selection and gate ablations](outputs/global_ppo_checkpoint_selection/report.md)
  compare both training regimes and a heuristic with the same gate on paired
  Combined-260 holdout traces.

The reports include reproduction commands and checkpoint hashes. Checkpoint
weights and detailed per-run traces are local artifacts.
