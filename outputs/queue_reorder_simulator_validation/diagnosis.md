# Restricted Queue-Reorder Simulator Validation

## Verdict

`QUEUE_REORDER_SIMULATOR_READY = True`

No PPO was trained. Reward, CT-GAE, Critic, SLO, workload, topology, Batch efficiency,
and benchmark profiles were not changed.

## 1. Control-space definition

The system now has two distinct decision epochs:

1. `TASK_ARRIVAL`: the global policy selects a destination Node.
2. `LOCAL_BATCH_DECISION`: only when a GPU is idle and its waiting queue is non-empty,
   the local controller selects one execution unit.

`queue_control_mode=fifo` preserves the validated strict FIFO backend. Its only local
action is `FIFO_HEAD`. `queue_control_mode=batch_reorder` exposes exactly three actions:
`FIFO_HEAD`, `RESNET_BATCH`, and `BERT_BATCH`. It never exposes a queue permutation or
an arbitrary single-task priority action.

## 2. Baseline and Proposed authority

Baselines may observe queue composition, Batch availability, network, GPU, slowdown,
and backlog for global Node routing, but their local queue action is fixed to
`FIFO_HEAD`. This is the experimental baseline control-space definition; it is not a
claim that traditional algorithms are theoretically unable to reorder.

Proposed has the same global routing opportunity plus restricted local authority: a
type Batch action extracts only the earliest four waiting tasks of that type, preserving
their relative FIFO order. It cannot preempt, wait for future arrivals, form Batch-2/3,
or promote a single task.

## 3. Local action mask

- Empty queue or busy GPU: `[False, False, False]`; no local decision epoch.
- Idle non-empty FIFO mode: `[True, False, False]`.
- Idle batch-reorder mode: `FIFO_HEAD=True`; each type action is true iff its waiting
  count is at least B=4.

## 4. Deterministic tests

| test | check | result |
| --- | --- | --- |
| 1 | Baseline FIFO barrier | PASS |
| 2 | Proposed full Batch crosses barrier | PASS |
| 3 | Same-type relative order preserved | PASS |
| 4 | Sub-B reorder invalid; FIFO proceeds | PASS |
| 5 | Both task types expose valid Batch actions | PASS |
| 6 | FIFO_HEAD always valid for idle non-empty queue | PASS |
| 7 | Current Batch cannot be preempted | PASS |
| 8 | Baseline controller has no reorder authority | PASS |
| 9 | SLO age preserved through bypass | PASS |
| 10 | Drain completes all tasks | PASS |
| 11 | No arbitrary single-task priority action | PASS |
| 12 | FIFO backward compatibility | PASS |

## 5. Complete queue transition traces

| case | mode | queue_before | local_observation_fifo_head | action_mask | action | execution_unit | batch_size | queue_after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fifo_barrier | fifo | R1 R2 B1 R3 R4 | resnet | [True, False, False] | FIFO_HEAD | R1 | 1 | R2 B1 R3 R4 |
| resnet_cross_barrier | batch_reorder | R1 R2 B1 R3 R4 | resnet | [True, True, False] | RESNET_BATCH | R1 R2 R3 R4 | 4 | B1 |
| resnet_relative_order | batch_reorder | R1 B1 R2 B2 R3 R4 | resnet | [True, True, False] | RESNET_BATCH | R1 R2 R3 R4 | 4 | B1 B2 |
| bert_cross_barrier | batch_reorder | R1 B1 R2 B2 B3 B4 | resnet | [True, False, True] | BERT_BATCH | B1 B2 B3 B4 | 4 | R1 R2 |
| sub_batch_falls_back_fifo | batch_reorder | B1 R1 R2 R3 | bert | [True, False, False] | FIFO_HEAD | B1 | 1 | R1 R2 R3 |
| both_types_available_choose_bert | batch_reorder | R1 B1 R2 B2 R3 B3 R4 B4 | resnet | [True, True, True] | BERT_BATCH | B1 B2 B3 B4 | 4 | R1 R2 R3 R4 |

## 6. Bypass and SLO trace

Task B1 kept `arrival_time=0.001`,
`queue_enter_time=0.001`, and its original FIFO sequence.
It was bypassed 1 time(s), accumulated
0.025s bypass delay, and `slo_missed=True`.
Reordering did not reset age, slack, deadline, or waiting time.

| task_id | task_type | arrival_time | dispatch_time | center_id | node_id | network_delay | queue_wait | compute_start_time | finish_time | compute_time | e2e_latency | slo | slo_met | slo_missed | batch_size | queue_enter_time | original_fifo_sequence_number | bypassed_count | total_bypassed_wait | max_continuous_bypass_time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | bert | 0.0 | 0.0 | C1 | N1 | 0.0 | 0.0 | 0.0 | 0.02 | 0.02 | 0.02 | 1.0 | True | False | 1 | 0.0 | 0 | 0 | 0.0 | 0.0 |
| B1 | bert | 0.001 | 0.001 | C1 | N1 | 0.0 | 0.044 | 0.045 | 0.065 | 0.020000000000000004 | 0.064 | 0.005 | False | True | 1 | 0.001 | 1 | 1 | 0.024999999999999998 | 0.024999999999999998 |
| R1 | resnet | 0.001 | 0.001 | C1 | N1 | 0.0 | 0.019 | 0.02 | 0.045 | 0.024999999999999998 | 0.044 | 1.0 | True | False | 4 | 0.001 | 2 | 0 | 0.0 | 0.0 |
| R2 | resnet | 0.001 | 0.001 | C1 | N1 | 0.0 | 0.019 | 0.02 | 0.045 | 0.024999999999999998 | 0.044 | 1.0 | True | False | 4 | 0.001 | 3 | 0 | 0.0 | 0.0 |
| R3 | resnet | 0.001 | 0.001 | C1 | N1 | 0.0 | 0.019 | 0.02 | 0.045 | 0.024999999999999998 | 0.044 | 1.0 | True | False | 4 | 0.001 | 4 | 0 | 0.0 | 0.0 |
| R4 | resnet | 0.001 | 0.001 | C1 | N1 | 0.0 | 0.019 | 0.02 | 0.045 | 0.024999999999999998 | 0.044 | 1.0 | True | False | 4 | 0.001 | 5 | 0 | 0.0 | 0.0 |

## 7. Bypass/starvation metrics

| reorder_batch_count | reorder_batch_task_count | fifo_batch_count | bypassed_task_count | mean_bypassed_wait | p95_bypassed_wait | max_bypassed_wait | bypassed_task_violation_rate | max_task_wait | starvation_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 4 | 0 | 1 | 0.024999999999999998 | 0.024999999999999998 | 0.024999999999999998 | 1.0 | 0.044 | 1 |

The starvation threshold is diagnostic only and never changes scheduling or Reward.

## 8. Local observation example

| waiting_resnet_count | waiting_bert_count | oldest_resnet_wait | oldest_bert_wait | minimum_resnet_slack | minimum_bert_slack | fifo_head_type | fifo_head_wait | fifo_head_slack | resnet_batch_available | bert_batch_available | gpu_type | slowdown_factor | current_time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 1 | 0.025 | 0.025 | 0.975 | 0.975 | bert | 0.025 | 0.975 | True | False | A100 | 1.0 | 0.025 |

No sequence embedding, attention, LSTM, GNN, or future-task prediction is present.

## 9. Backward compatibility

The original `Simulator` and `ComputeNode.pop_next_execution_unit` remain the FIFO
backend. Existing RR, Least Queue, Original Greedy, and Uniform Random implementations
were not changed. In FIFO queue-control mode even a supplied local reorder controller is
not called, so baseline authority cannot escape the fixed `FIFO_HEAD` action.

## 10. Stop condition

Deterministic interface validation is complete. No PPO training, formal load sweep, or
MSL experiment was run.
