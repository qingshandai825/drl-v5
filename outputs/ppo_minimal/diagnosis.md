# Minimal PPO Diagnosis

**Status:** COLLAPSE DETECTED - stopped without adding mechanisms.

## Fixed scope

The simulator, topology, workload definition, normalized global state, committed backlog,
one-stage global node action, Holding Cost + Deadline Miss reward, RR/Greedy/DDQN,
network delay, slowdown, and no-Batch/no-priority/no-preemption semantics were unchanged.
No counterfactual reward, TCF, LSTM, attention, or reward shaping was added.

## 1. Did PPO show the same node concentration as DDQN?

PPO top-1/top-2 assignment ratios are 1.000000 /
1.000000, with violation rate 1.000000.
DDQN top-1/top-2 ratios are 0.819554 /
1.000000, with violation rate 1.000000.

Collapse rule: top-2 > 0.80 **and**
violation rate >= 0.95.
Result: collapse.

This is an assignment-level collapse, but not an entropy collapse. The sampled
training policy retained high entropy and its rollout reward improved, while
deterministic argmax selected N4 for every measured task. Thus the actor kept a
persistent N4 logit advantage across observed states even though its categorical
distribution remained broad. PPO reproducing the failure means value-based learning
alone is not a sufficient explanation for the DDQN collapse. This minimal run cannot
separate limited actor training from weak state-dependent credit in the unchanged
State/Reward chain, so it does not claim a stronger causal diagnosis.

## 2. Is continuous-time GAE using delta_t?

Yes. Every transition stores the measured interval between consecutive Task Arrival
decision epochs. Observed delta_t range was
[0.000000228, 0.073030659] seconds;
the mean gamma_k range across rollouts was
[0.992719615, 0.993728082].
The implementation uses gamma_k = exp(-rho * delta_t_k) and
lambda_k = gae_lambda ** (delta_t_k / gae_time_unit_s), followed by
A_k = delta_k + gamma_k * lambda_k * A_(k+1). Delta_t variation detected: True.

All rollouts recorded terminated=False, truncated=True, and a finite V(s_T)
bootstrap: True. Training rollouts were not drained.

## 3. Did policy entropy fall too early?

First/last-quarter update entropy: 2.175359 -> 2.076653;
maximum nine-node entropy is 2.197225.
Premature entropy collapse detected: False.
Evaluation uses deterministic argmax; its mean categorical entropy is reported separately.

## 4. Did value loss diverge?

First/last-quarter value loss: 1171.812557 -> 21.489329.
Abnormal divergence detected by the finite/large-growth check: False.

Training trend (first -> last quarter):

- mean reward: -0.289826 -> -0.124350
- holding cost/step: 0.104674 -> 0.063577
- deadline miss rate: 0.185152 -> 0.060773

## 5. Static 144 tasks/s comparison

All policies used the same test workload trace (seed 5252).

| policy | slo_goodput | violation_rate | mean_e2e | p95_e2e | p99_e2e | mean_queue_wait | throughput | top1_assignment_ratio | top2_assignment_ratio | policy_entropy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| round_robin | 146.800000 | 0.007885 | 0.055605 | 0.094520 | 0.117756 | 0.003587 | 147.966667 | 0.111286 | 0.222573 |  |
| greedy | 147.966667 | 0.000000 | 0.044449 | 0.065000 | 0.075000 | 0.007324 | 147.966667 | 0.261545 | 0.523091 |  |
| ddqn | 0.000000 | 1.000000 | 32.175116 | 64.889824 | 67.766258 | 32.130627 | 147.966667 | 0.819554 | 1.000000 |  |
| ppo | 0.000000 | 1.000000 | 50.439452 | 83.783080 | 86.725837 | 50.400936 | 147.966667 | 1.000000 | 1.000000 | 2.134082 |

PPO minus RR violation rate: 0.992115.
PPO minus Greedy violation rate: 1.000000.
PPO minus DDQN violation rate: 0.000000.

## 6. Should training expand to dynamic scenarios?

False. Expansion is recommended only if PPO avoids DDQN-like collapse,
improves substantially over DDQN, the training reward does not persistently worsen,
and value loss remains finite. This run does not claim PPO must beat Greedy.
