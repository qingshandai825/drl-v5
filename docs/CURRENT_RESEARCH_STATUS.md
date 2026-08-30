# Current Research Status

## 1. Thesis / project goal

This project studies a Global DRL Scheduler for heterogeneous computing-power
networks. The scheduler jointly observes Network, Compute, Queue, Batch, and SLO
information and works with the frozen `SafeBatchReorderHeuristic` local
controller.

## 2. Current architecture

```text
Task Arrival
→ Global Scheduler
→ Node
→ Network
→ Node Queue
→ SafeBatchReorderHeuristic
→ GPU
→ Completion
```

The Global Scheduler makes a one-stage node-selection action over `N1` through
`N9` at each task-arrival decision epoch.

## 3. Current frozen local controller

`SafeBatchReorderHeuristic` is the frozen local queue controller used by the
current Global PPO research line. Earlier Local PPO studies remain available as
diagnostic history, but Local PPO is not the current main method.

## 4. Current Global PPO status

The existing diagnostics support the following current state:

- Actor representation is sufficient for the node-ranking task.
- Queue awareness has been learned.
- Batch awareness has been learned.
- Compute awareness has been learned.
- Dynamic Network awareness is not reproducible across training replicas.
- Combined-260 still has a severe tail-latency problem.

## 5. Important positive result

The fixed 72-rollout Static-260 development comparison reports:

| Policy | SLO goodput (tasks/s) | Violation rate | P99 E2E |
| --- | ---: | ---: | ---: |
| Global PPO | 256.9 | 1.02% | 0.151 s |
| BatchAwareGreedy | 248.2 | 4.32% | 0.132 s |

Global PPO exceeds BatchAwareGreedy in goodput and violation rate in this
Static-260 experiment, but does not exceed it on P99 latency. See the
[training-horizon diagnosis](../outputs/global_ppo_training_horizon_scan/diagnosis.md)
for the complete confidence intervals and checkpoint semantics.

## 6. Current Combined result

The latest controlled Combined-260 gradient-clipping isolation reports:

| Policy | SLO goodput (tasks/s) | Violation rate | P99 E2E | Mean queue wait | Mean queue depth |
| --- | ---: | ---: | ---: | ---: | ---: |
| BatchAwareGreedy | 219.42 | 15.81% | 0.176 s | 0.038 s | 1.09 |
| PPO, joint clipping | 214.98 | 17.51% | 2.754 s | 0.539 s | 11.99 |
| PPO, separate clipping | 227.60 | 12.70% | 3.086 s | 0.428 s | 6.33 |

Separate Actor/Critic clipping improves some aggregate means but does not repair
the Combined tail-latency failure or make Dynamic Network learning reproducible.
The authoritative details and paired confidence intervals are in the
[gradient-clipping isolation diagnosis](../outputs/global_ppo_gradient_clipping_isolation/diagnosis.md).

## 7. Latest diagnosis chain

The current logical chain is:

1. [Actor learning sanity](../outputs/global_ppo_actor_sanity/diagnosis.md)
2. [Training horizon / update sufficiency](../outputs/global_ppo_training_horizon_scan/diagnosis.md)
3. [Dynamic Network awareness](../outputs/global_ppo_dynamic_network_diagnosis/diagnosis.md)
4. [Network feature learning failure](../outputs/network_feature_learning_failure_diagnosis/diagnosis.md)
5. [Center identity / randomized Network baseline](../outputs/center_identity_network_shortcut_diagnosis/diagnosis.md)
6. [Actor / Critic gradient clipping isolation](../outputs/global_ppo_gradient_clipping_isolation/diagnosis.md)

The evidence has excluded or failed to support the following as the current
root cause:

- a Network input-pipeline bug;
- unhealthy Network normalization or scaling;
- insufficient Actor representation;
- insufficient Network variation;
- a weak observed Network-advantage signal;
- a confirmed Center shortcut;
- joint gradient clipping as a Network-specific root cause.

## 8. Current next research question

Why does PPO fail to learn Dynamic Network awareness reproducibly in Combined
environments, despite learning Queue, Batch, and Compute?

This status document records the current question only. It does not prescribe
or implement a new algorithmic mechanism.
