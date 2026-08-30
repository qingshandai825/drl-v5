# Strict FIFO Opportunistic Batch Simulator Diagnosis

## Model definition

Each ComputeNode has one GPU server and one global FIFO task queue. With configured
`B=4`, the idle GPU examines only the FIFO prefix: the first four tasks execute as a
Batch-4 only when all four have the same task type. Every other case immediately
executes the single FIFO-head task as Batch-1.

There is no timeout, partial batch, Batch-2/3, queue reordering, type-specific queue,
look-ahead extraction, or deliberate GPU waiting. Timeout-flush and partial-batch
ratios are therefore intentionally undefined.

## Deterministic tests

All 12 scoped tests passed. The full repository suite passed separately.

| test | result | check |
| --- | --- | --- |
| 1 | PASS | R R R R -> Batch-4 |
| 2 | PASS | R R R B -> FIFO-head Batch-1 only |
| 3 | PASS | R R R -> immediate Batch-1 without waiting |
| 4 | PASS | R B R R R R -> 1, 1, 4 |
| 5 | PASS | R^4 B^4 -> two FIFO Batch-4 units |
| 6 | PASS | arrival during Batch-4 queues; GPU stays serial |
| 7 | PASS | Batch-4 members share compute start and finish |
| 8 | PASS | batch-size-specific profile lookup |
| 9 | PASS | FIFO waiting preserves original-arrival SLO miss |
| 10 | PASS | Drain completes a sub-B tail without waiting |
| 11 | PASS | RR / Least Queue / Greedy remain batch-unaware |
| 12 | PASS | different-type FIFO barrier is never crossed |

## Complete FIFO queue transition traces

| case | step | queue_before | execution_unit | batch_size | queue_after |
| --- | --- | --- | --- | --- | --- |
| A | 1 | R1 R2 R3 R4 B1 | R1 R2 R3 R4 | 4 | B1 |
| A | 2 | B1 | B1 | 1 | [] |
| B | 1 | R1 R2 R3 B1 R4 | R1 | 1 | R2 R3 B1 R4 |
| B | 2 | R2 R3 B1 R4 | R2 | 1 | R3 B1 R4 |
| B | 3 | R3 B1 R4 | R3 | 1 | B1 R4 |
| B | 4 | B1 R4 | B1 | 1 | R4 |
| B | 5 | R4 | R4 | 1 | [] |
| E | 1 | R1 B1 R2 R3 R4 R5 | R1 | 1 | B1 R2 R3 R4 R5 |
| E | 2 | B1 R2 R3 R4 R5 | B1 | 1 | R2 R3 R4 R5 |
| E | 3 | R2 R3 R4 R5 | R2 R3 R4 R5 | 4 | [] |

The traces show that a different-type task is a strict barrier. Later same-type tasks
never cross it to create a batch.

## Serial GPU Batch execution trace

| batch_size | task_type | node_id | gpu_type | batch_start_time | batch_finish_time | task_ids | measurement_task_count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | bert | N1 | A100 | 0.0 | 0.02 | B0 | 1 |
| 4 | resnet | N1 | A100 | 0.02 | 0.045 | R1,R2,R3,R4 | 4 |
| 1 | bert | N1 | A100 | 0.045 | 0.065 | B1 | 1 |

`B1` arrived at 0.030 while the ResNet Batch-4 was running and started only at
0.045, after that batch finished. No second execution unit
ran in parallel.

## Profile lookup trace

| task_type | gpu_type | batch_size | base_service_time_s | source_type |
| --- | --- | --- | --- | --- |
| resnet | A100 | 1 | 0.01 | synthetic_batch_validation |
| resnet | A100 | 4 | 0.025 | synthetic_batch_validation |
| bert | A100 | 1 | 0.02 | synthetic_batch_validation |
| bert | A100 | 4 | 0.05 | synthetic_batch_validation |

These values are synthetic mechanism-validation fixtures only. For both task types,
`T_batch4 > T_batch1` and `T_batch4 / 4 < T_batch1`. No Batch-4 value was added to the
formal benchmark calibration. Enabling Batch with a missing `(task_type, gpu_type, 4)`
profile raises an explicit error.

## Batch metrics

| batches_completed | batch1_count | batchB_count | mean_actual_batch_size | tasks_processed_in_batch_ratio | batchB_execution_ratio |
| --- | --- | --- | --- | --- | --- |
| 3 | 2 | 1 | 2.0 | 0.6666666666666666 | 0.3333333333333333 |

## SLO and Drain validation

The deadline remains `original arrival_time + SLO`. Task `B1` waited behind the active
Batch-4 and correctly recorded `slo_missed=True`. Measurement ended at
0.060; the final Batch-1 completed at 0.065 during Drain, and
`drained=True`. A queue tail smaller than B is therefore never
left waiting for future arrivals.

## Baseline scheduler integrity

RR, Least Queue, and Greedy source files were not modified in this Batch stage. Their
node-selection definitions receive no batch-fill, same-type, FIFO-sequence, or batch
cost information. All policies can benefit only from opportunities naturally created
after their unchanged node assignments.

## Difference from the No-Batch simulator

No-Batch always dequeues one FIFO-head task and uses the batch-size-1 benchmark. The
new optional backend replaces `current_task` with a serial `current_batch`, permits only
sizes 1 or B, performs explicit `(task_type, gpu_type, batch_size)` lookup, completes all
members together, and records batch execution/aggregate metrics. With
`batch.enabled=false`, the prior Batch-1 behavior remains the default.

This validation does not train PPO, modify Reward/State/policies, run a load sweep, or
compute MSL.
