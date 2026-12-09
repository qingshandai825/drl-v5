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

The current Global PPO hybrid architecture, safety gate, verified multi-load
results and failure boundary, diagnosis chain, and paper progress are summarized in
[`docs/CURRENT_RESEARCH_STATUS.md`](docs/CURRENT_RESEARCH_STATUS.md).
