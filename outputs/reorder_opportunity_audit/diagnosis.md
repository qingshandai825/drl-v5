# Reorder Opportunity Audit

## Verdict

- `PRIMARY_LIMITATION = OPPORTUNITY_SCARCITY`
- `REORDER_SIGNAL_SUFFICIENT_FOR_RL = False`

This audit is read-only instrumentation over real simulation decisions. PPO, Reward,
routing, Greedy, SafeBatchReorderHeuristic, queue-control semantics, profiles, workload,
topology, and SLO are unchanged. No MSL or formal sweep was run.

## A-C. Queue length and same-type availability

For BatchAwareGreedy + SafeBatchReorder, the weighted mean queue length is
1.1205. The dominant queue-length bucket is `1`; queues of length
1-3 account for 99.9518% of local decisions. A waiting type count >=4 appears
in 0.0232% of decisions.

## D-E. FIFO versus true cross-barrier opportunity

FIFO_BATCH_AVAILABLE rate = 0.0232%. CROSS_BARRIER_OPPORTUNITY_RATE =
0.0000%. This distinguishes an already batchable FIFO prefix from an additional
opportunity created only by restricted reorder.

## F. Primary cause of missing reorder value

The declared limitation is **OPPORTUNITY_SCARCITY**, using preregistered diagnostic cutoffs:
cross-barrier <1% plus at least 80% queue length 1-3 means scarcity; >=1% opportunity,
<20% selection, and >=80% deadline-risk rejection means conservative heuristic.

## G-H. Heuristic use and rejection reasons

Across 0 real cross-barrier states, SafeBatchReorderHeuristic selected a
reorder action 0 times (0.0000%). Among rejected cases,
the BYPASS_DEADLINE_RISK share is 0.0000%. `OTHER` rows, if any, retain concrete
details in `reorder_rejection_summary.csv`.
The real-case count is 0; when it is zero, `cross_barrier_examples.csv`
contains the complete trace schema but no artificial examples.

(empty)

## I. Node concentration

| node_id | gpu_type | cross_opportunities | decisions | cross_rate |
| --- | --- | --- | --- | --- |
| N1 | A100 | 0.000000 | 13302.000000 | 0.000000 |
| N2 | A100 | 0.000000 | 12868.000000 | 0.000000 |
| N3 | T4 | 0.000000 | 5867.000000 | 0.000000 |
| N4 | A100 | 0.000000 | 9126.000000 | 0.000000 |
| N5 | T4 | 0.000000 | 3324.000000 | 0.000000 |
| N6 | T4 | 0.000000 | 2641.000000 | 0.000000 |
| N7 | A100 | 0.000000 | 3394.000000 | 0.000000 |
| N8 | T4 | 0.000000 | 780.000000 | 0.000000 |
| N9 | T4 | 0.000000 | 520.000000 | 0.000000 |

This table directly shows whether opportunities concentrate on T4 nodes rather than
assuming that slower GPUs are responsible.

## J. Load trend

| load_ratio | decisions | mean_queue_length | mean_seed_p95_queue_length | cross_rate | type_count_sufficient_rate |
| --- | --- | --- | --- | --- | --- |
| 0.600000 | 12998 | 1.035082 | 1.168411 | 0.000000 | 0.000000 |
| 0.800000 | 17235 | 1.097244 | 1.838178 | 0.000000 | 0.000058 |
| 1.000000 | 21589 | 1.190421 | 2.168604 | 0.000000 | 0.000510 |

## K. Perfect-controller opportunity upper bound

The mean decision-state upper bound on extra Batch-task ratio is 0.0000%. It is
an opportunity count only, not a prediction of latency, SLO, throughput, or independently
packable counterfactual batches.

## Recommendation

Run a higher arrival-rate Batch capacity/opportunity scan before any RL training.

The audit stops here and does not implement the recommendation automatically.
