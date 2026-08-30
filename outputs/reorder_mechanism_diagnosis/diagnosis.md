# Batch-aware Routing and Restricted Reorder Mechanism Diagnosis

## Verdict

- `BATCH_AWARE_ROUTING_USEFUL = False`
- `QUEUE_REORDER_NET_BENEFIT = False`
- `STARVATION_ACCEPTABLE = True`
- `READY_FOR_RL_QUEUE_CONTROL = False`

No PPO was trained. Reward, workload, topology, Batch profiles, and the validated
queue-reorder simulator were not modified. This is a small mechanism study, not a
formal load sweep or MSL experiment. Every comparison uses three paired environment
seeds with identical workload/network/compute traces.

## Mechanism definitions

Original Greedy remains `network + committed backlog + estimated service time`.
`BatchAwareGreedyFIFO` subtracts a physical-time benefit with `lambda_batch=1.0`:
`min((same_type_waiting + same_type_inflight + 1)/4, 1) * max(0, T1-T4/4)`.
The benefit is measured in seconds, the same unit as base cost; no normalization or
searched bonus is used. Its local action remains fixed to FIFO_HEAD.

`SafeBatchReorderHeuristic` compares the profile saving `4*T1-T4`, but rejects a type
Batch whenever any actually bypassed task has remaining slack no greater than the
slowdown-adjusted Batch service time. It uses no prediction or lookahead.

## A-B. Batch-aware routing versus Original Greedy

Mean paired Batch-task-ratio change = 0.000562; mean violation change =
(the Batch-ratio improvement has a positive paired 95% CI lower bound in at least one cell: False);
0.000082; mean assignment-CV change = -0.006550. Positive CV
change indicates greater node imbalance.

| scenario | load_ratio | policy | violation_rate_mean | slo_goodput_mean | p99_e2e_mean | assignment_cv_mean |
| --- | --- | --- | --- | --- | --- | --- |
| static | 0.600000 | original_greedy_fifo | 0.000000 | 108.316667 | 0.065024 | 1.138618 |
| static | 0.600000 | batch_aware_greedy_fifo | 0.000000 | 108.316667 | 0.065000 | 1.130156 |
| static | 0.600000 | batch_aware_greedy_reorder | 0.000000 | 108.316667 | 0.065000 | 1.130156 |
| static | 0.800000 | original_greedy_fifo | 0.000000 | 143.650000 | 0.074997 | 0.897485 |
| static | 0.800000 | batch_aware_greedy_fifo | 0.000000 | 143.650000 | 0.074975 | 0.892705 |
| static | 0.800000 | batch_aware_greedy_reorder | 0.000000 | 143.650000 | 0.074975 | 0.892705 |
| static | 1.000000 | original_greedy_fifo | 0.000190 | 180.150000 | 0.084189 | 0.671086 |
| static | 1.000000 | batch_aware_greedy_fifo | 0.000095 | 180.166667 | 0.084641 | 0.665782 |
| static | 1.000000 | batch_aware_greedy_reorder | 0.000095 | 180.166667 | 0.084641 | 0.665782 |
| combined | 0.600000 | original_greedy_fifo | 0.000000 | 108.316667 | 0.077629 | 1.040463 |
| combined | 0.600000 | batch_aware_greedy_fifo | 0.000000 | 108.316667 | 0.077305 | 1.029459 |
| combined | 0.600000 | batch_aware_greedy_reorder | 0.000000 | 108.316667 | 0.077305 | 1.029459 |
| combined | 0.800000 | original_greedy_fifo | 0.000115 | 143.633333 | 0.088943 | 0.802167 |
| combined | 0.800000 | batch_aware_greedy_fifo | 0.000234 | 143.616667 | 0.089792 | 0.798674 |
| combined | 0.800000 | batch_aware_greedy_reorder | 0.000234 | 143.616667 | 0.089792 | 0.798674 |
| combined | 1.000000 | original_greedy_fifo | 0.002751 | 179.683333 | 0.102155 | 0.601390 |
| combined | 1.000000 | batch_aware_greedy_fifo | 0.003219 | 179.600000 | 0.102427 | 0.595133 |
| combined | 1.000000 | batch_aware_greedy_reorder | 0.003219 | 179.600000 | 0.102427 | 0.595133 |

## C-E-I. FIFO versus restricted reorder under identical routing

Mean paired changes (reorder minus FIFO): Batch-task ratio 0.000000,
SLO goodput 0.000000, violation 0.000000, P99
0.000000. Positive Batch ratio/goodput and negative violation/P99 are beneficial.

| scenario | load_ratio | policy | tasks_processed_in_batch_ratio_mean | reorder_batch_count_mean | fifo_batch_count_mean |
| --- | --- | --- | --- | --- | --- |
| static | 0.600000 | original_greedy_fifo | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | batch_aware_greedy_fifo | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | batch_aware_greedy_reorder | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | original_greedy_fifo | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | batch_aware_greedy_fifo | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | batch_aware_greedy_reorder | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | original_greedy_fifo | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | batch_aware_greedy_fifo | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | batch_aware_greedy_reorder | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | original_greedy_fifo | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | batch_aware_greedy_fifo | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | batch_aware_greedy_reorder | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | original_greedy_fifo | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | batch_aware_greedy_fifo | 0.000456 | 0.000000 | 0.333333 |
| combined | 0.800000 | batch_aware_greedy_reorder | 0.000456 | 0.333333 | 0.000000 |
| combined | 1.000000 | original_greedy_fifo | 0.001091 | 0.000000 | 1.000000 |
| combined | 1.000000 | batch_aware_greedy_fifo | 0.004004 | 0.000000 | 3.666667 |
| combined | 1.000000 | batch_aware_greedy_reorder | 0.004004 | 3.666667 | 0.000000 |

## F. Task-type fairness

No task type is declared sacrificed unless its mean violation increases by more than
0.02 in at least one scenario/load cell. Observed sacrifice = False.

| scenario | load_ratio | task_type | reorder_minus_fifo_violation | reorder_minus_fifo_batch_ratio |
| --- | --- | --- | --- | --- |
| combined | 0.600000 | bert | 0.000000 | 0.000000 |
| combined | 0.600000 | resnet | 0.000000 | 0.000000 |
| combined | 0.800000 | bert | 0.000000 | 0.000000 |
| combined | 0.800000 | resnet | 0.000000 | 0.000000 |
| combined | 1.000000 | bert | 0.000000 | 0.000000 |
| combined | 1.000000 | resnet | 0.000000 | 0.000000 |
| static | 0.600000 | bert | 0.000000 | 0.000000 |
| static | 0.600000 | resnet | 0.000000 | 0.000000 |
| static | 0.800000 | bert | 0.000000 | 0.000000 |
| static | 0.800000 | resnet | 0.000000 | 0.000000 |
| static | 1.000000 | bert | 0.000000 | 0.000000 |
| static | 1.000000 | resnet | 0.000000 | 0.000000 |

## G-H. Bypass safety and starvation

| scenario | load_ratio | policy | bypassed_task_count_mean | bypassed_task_violation_rate_mean | starvation_count_mean |
| --- | --- | --- | --- | --- | --- |
| static | 0.600000 | original_greedy_fifo | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | batch_aware_greedy_fifo | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | batch_aware_greedy_reorder | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | original_greedy_fifo | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | batch_aware_greedy_fifo | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | batch_aware_greedy_reorder | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | original_greedy_fifo | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | batch_aware_greedy_fifo | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | batch_aware_greedy_reorder | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | original_greedy_fifo | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | batch_aware_greedy_fifo | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | batch_aware_greedy_reorder | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | original_greedy_fifo | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | batch_aware_greedy_fifo | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | batch_aware_greedy_reorder | 0.000000 | 0.000000 | 0.000000 |
| combined | 1.000000 | original_greedy_fifo | 0.000000 | 0.000000 | 0.333333 |
| combined | 1.000000 | batch_aware_greedy_fifo | 0.000000 | 0.000000 | 0.000000 |
| combined | 1.000000 | batch_aware_greedy_reorder | 0.000000 | 0.000000 | 0.000000 |

Starvation uses the frozen simulator diagnostic threshold and never intervenes in
scheduling or Reward. The complete per-type and per-cell uncertainty estimates are in
the CSV outputs.

## Stop condition

The experiment stops here. No PPO, Reward change, MSL, formal sweep, attention,
counterfactual reward, or Batch-efficiency tuning was performed.
