# Higher Arrival-Rate Batch Capacity / Opportunity Scan

## Verdict

- `REORDER_RELEVANT_REGION_FOUND = True`
- `RECOMMENDED_REORDER_RATES = [260, 280, 300, 320]`
- Reason: a stable reorder-relevant interval was identified.

This is a development capacity/opportunity diagnosis, not MSL or a policy comparison.
Global routing is frozen to `BatchAwareGreedyFIFO`; local authority is fixed to
`FIFO_HEAD`. PPO, Reward, Batch profiles, Batch size, SLO, workload mix, topology,
and queue-control semantics are unchanged.

## A-C. Onset rates

- First clear relative waiting-queue buildup: **260 tasks/s**.
- First same-type >=4 rate no longer extremely rare (0.1% diagnostic reference): **180 tasks/s**.
- First observed real `CROSS_BARRIER_BATCH_AVAILABLE`: **200 tasks/s**.

The 0.1% value is an onset description only; region selection below combines queue,
opportunity, growth, latency, and SLO trends rather than declaring success from one cutoff.

## D. Continuous rate trend

| scenario | arrival_rate_tasks_per_second | mean_queue_length_mean | p95_queue_length_mean | type_count_sufficient_rate_mean | fifo_batch_available_ratio_mean | CROSS_BARRIER_OPPORTUNITY_RATE_mean | queue_growth_slope_mean | violation_rate_mean | p99_e2e_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| combined | 180 | 1.216752 | 2.333333 | 0.001007 | 0.001007 | 0.000000 | -0.050871 | 0.003219 | 0.102427 |
| combined | 200 | 1.311649 | 2.666667 | 0.002167 | 0.002084 | 0.000083 | -0.065273 | 0.009150 | 0.111829 |
| combined | 220 | 1.438536 | 2.666667 | 0.004126 | 0.003362 | 0.000763 | -0.128107 | 0.029729 | 0.125881 |
| combined | 240 | 1.622077 | 3.000000 | 0.011885 | 0.009307 | 0.002578 | -0.200465 | 0.070984 | 0.143104 |
| combined | 260 | 1.925665 | 4.000000 | 0.029800 | 0.021748 | 0.008052 | -0.120209 | 0.153419 | 0.163019 |
| combined | 280 | 2.387988 | 5.000000 | 0.078413 | 0.041734 | 0.036678 | -0.255401 | 0.297268 | 0.193304 |
| combined | 300 | 2.968293 | 6.333333 | 0.169877 | 0.074035 | 0.095842 | -0.211034 | 0.424286 | 0.246494 |
| combined | 320 | 4.110499 | 8.666667 | 0.341902 | 0.114891 | 0.227011 | -0.428223 | 0.607627 | 0.315370 |
| combined | 340 | 19.706577 | 43.000000 | 0.794530 | 0.139990 | 0.654539 | 14.387340 | 0.888920 | 1.098769 |
| combined | 360 | 45.501396 | 96.666667 | 0.924551 | 0.133343 | 0.791208 | 39.843554 | 0.957286 | 2.365607 |
| combined | 380 | 84.078023 | 170.000000 | 0.985029 | 0.123713 | 0.861316 | 64.877120 | 0.993361 | 4.036054 |
| static | 180 | 1.162645 | 2.000000 | 0.000000 | 0.000000 | 0.000000 | -0.008362 | 0.000095 | 0.084641 |
| static | 200 | 1.227323 | 2.000000 | 0.000425 | 0.000425 | 0.000000 | -0.001278 | 0.000257 | 0.090204 |
| static | 220 | 1.322176 | 2.333333 | 0.001298 | 0.001298 | 0.000000 | -0.053194 | 0.001358 | 0.100406 |
| static | 240 | 1.454654 | 3.000000 | 0.002943 | 0.002803 | 0.000140 | -0.057724 | 0.007284 | 0.113603 |
| static | 260 | 1.698366 | 3.000000 | 0.009763 | 0.008582 | 0.001181 | 0.048780 | 0.042598 | 0.131109 |
| static | 280 | 2.034268 | 4.000000 | 0.030666 | 0.021751 | 0.008915 | 0.013124 | 0.130798 | 0.152451 |
| static | 300 | 2.476009 | 5.000000 | 0.076011 | 0.044409 | 0.031602 | 0.171312 | 0.258734 | 0.175354 |
| static | 320 | 3.013610 | 5.666667 | 0.162463 | 0.078913 | 0.083550 | -0.027526 | 0.404343 | 0.195163 |
| static | 340 | 3.733555 | 7.000000 | 0.302334 | 0.120661 | 0.181673 | 0.061324 | 0.541527 | 0.228814 |
| static | 360 | 7.150183 | 16.666667 | 0.602526 | 0.168629 | 0.433897 | 3.481069 | 0.746855 | 0.497756 |
| static | 380 | 53.251322 | 114.383333 | 0.966206 | 0.135896 | 0.830310 | 40.121603 | 0.983360 | 2.761108 |

## E. Static versus Combined

- Static first exits LIGHT: **280 tasks/s**.
- Combined first exits LIGHT: **260 tasks/s**.

## F. A100 versus T4

- A100: first relative buildup/opportunity signal = `200`
- T4: first relative buildup/opportunity signal = `280`

No GPU type is presumed to congest first; these entries are derived from node-level traces.

## G-I. Diagnostic regions

| scenario | arrival_rate_tasks_per_second | diagnostic_region | queue_vs_180_multiple | cross_barrier_opportunity_rate | queue_growth_slope | violation_rate |
| --- | --- | --- | --- | --- | --- | --- |
| combined | 180 | LIGHT | 1.000000 | 0.000000 | -0.050871 | 0.003219 |
| combined | 200 | LIGHT | 1.077992 | 0.000083 | -0.065273 | 0.009150 |
| combined | 220 | LIGHT | 1.182275 | 0.000763 | -0.128107 | 0.029729 |
| combined | 240 | LIGHT | 1.333120 | 0.002578 | -0.200465 | 0.070984 |
| combined | 260 | REORDER_RELEVANT | 1.582627 | 0.008052 | -0.120209 | 0.153419 |
| combined | 280 | REORDER_RELEVANT | 1.962592 | 0.036678 | -0.255401 | 0.297268 |
| combined | 300 | REORDER_RELEVANT | 2.439521 | 0.095842 | -0.211034 | 0.424286 |
| combined | 320 | REORDER_RELEVANT | 3.378255 | 0.227011 | -0.428223 | 0.607627 |
| combined | 340 | OVERLOADED_UNSTABLE | 16.196050 | 0.654539 | 14.387340 | 0.888920 |
| combined | 360 | OVERLOADED_UNSTABLE | 37.395784 | 0.791208 | 39.843554 | 0.957286 |
| combined | 380 | OVERLOADED_UNSTABLE | 69.100377 | 0.861316 | 64.877120 | 0.993361 |
| static | 180 | LIGHT | 1.000000 | 0.000000 | -0.008362 | 0.000095 |
| static | 200 | LIGHT | 1.055631 | 0.000000 | -0.001278 | 0.000257 |
| static | 220 | LIGHT | 1.137214 | 0.000000 | -0.053194 | 0.001358 |
| static | 240 | LIGHT | 1.251160 | 0.000140 | -0.057724 | 0.007284 |
| static | 260 | LIGHT | 1.460779 | 0.001181 | 0.048780 | 0.042598 |
| static | 280 | REORDER_RELEVANT | 1.749690 | 0.008915 | 0.013124 | 0.130798 |
| static | 300 | REORDER_RELEVANT | 2.129635 | 0.031602 | 0.171312 | 0.258734 |
| static | 320 | REORDER_RELEVANT | 2.592030 | 0.083550 | -0.027526 | 0.404343 |
| static | 340 | REORDER_RELEVANT | 3.211261 | 0.181673 | 0.061324 | 0.541527 |
| static | 360 | OVERLOADED_UNSTABLE | 6.149930 | 0.433897 | 3.481069 | 0.746855 |
| static | 380 | OVERLOADED_UNSTABLE | 45.801892 | 0.830310 | 40.121603 | 0.983360 |

These are diagnostic labels, not stability proofs or formal MSL claims. `OVERLOADED_UNSTABLE`
requires severe latency/SLO deterioration plus either a positive queue-growth trend whose
95% CI excludes zero or a large positive Measurement growth relative to the observed local
queue scale. `REORDER_RELEVANT` requires relative queue buildup plus observed cross-barrier
opportunity without that combined instability evidence. A recommended absolute rate is
excluded if either scenario is already classified unstable.

## J. Does opportunity appear only after collapse?

`OPPORTUNITY_ONLY_AFTER_CLEAR_INSTABILITY = False`. First observed cross-barrier
rate is `200`; first diagnostically
unstable rate is `340`.

## K. Opportunity upper bound

The largest per-run perfect-controller opportunity upper bound is **260.3859%** of
completed measurement tasks. Values above 100% are possible because the same waiting tasks
can appear in multiple consecutive decision-state opportunities; this is deliberately a loose
decision-state opportunity bound, not an independently packable or physically realizable task
fraction, and it does not predict SLO, latency, or throughput improvement.

## L. Recommended FIFO-vs-Reorder rates

`[260, 280, 300, 320]` spans at most four observed, non-unstable reorder-relevant rates from onset
through the upper edge of the candidate interval. No policy comparison is run here.

## Scan extent and stop

Scanned absolute rates: `[180, 200, 220, 240, 260, 280, 300, 320, 340, 360, 380]`. Extended beyond 360 tasks/s: `True`.
The experiment stops here without PPO training, policy changes, MSL, or a formal sweep.
