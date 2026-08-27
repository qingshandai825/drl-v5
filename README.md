# Computing Network Scheduling Simulator

A minimal, reproducible discrete-event simulator for global task scheduling across
heterogeneous compute centers. Batch processing is intentionally out of scope.

## Quick start

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.experiments.capacity_scan --config configs/base.yaml
python -m src.experiments.compare_policies --config configs/base.yaml --load-ratio 0.8
```

The capacity scan writes `outputs/capacity_scan/capacity_scan.csv` and records the
estimated saturation rate in `outputs/capacity_scan/lambda_sat.json`. Policy
comparison replays identical workload, network, and compute traces for every
policy and writes each run under `outputs/compare_<ratio>/`.

