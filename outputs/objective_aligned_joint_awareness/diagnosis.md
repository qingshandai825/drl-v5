# Objective-Aligned Joint Awareness Evaluation

## Verdict

- `BRANCH_REPLAY_DETERMINISTIC = True`
- `ACTION_VALUE_LANDSCAPE_VALID = True`
- `PPO_TOP1_OBJECTIVE_ALIGNED = False`
- `PPO_PAIRWISE_OBJECTIVE_ALIGNED = False`
- `PPO_RANK_OBJECTIVE_ALIGNED = False`
- `PPO_REGRET_BETTER_THAN_RANDOM = False`
- `NETWORK_SHIFT_OBJECTIVE_ALIGNED = False`
- `COMPUTE_SHIFT_OBJECTIVE_ALIGNED = False`
- `QUEUE_REGIME_ALIGNMENT_RETAINED = False`
- `BATCH_REGIME_ALIGNMENT_RETAINED = False`
- `JOINT_STATE_DEPENDENT_ALIGNMENT = False`
- `OBJECTIVE_ALIGNED_JOINT_AWARENESS_SUPPORTED = False`
- `SLO_CAUSAL_USE_SEPARATELY_PROVEN = False`
- `COMBINED_TAIL_PROBLEM_REMAINS = True`
- `pairwise_mean = 0.5029545944251826`
- `pairwise_ci95_low = 0.4793681027062113`
- `rank_mean = 0.0011995473966394524`
- `rank_ci95_low = -0.05704396834087022`
- `random_minus_ppo_regret = -0.03003370850621095`
- `regret_advantage_ci95_low = -0.05619393570318834`
- `OLD_MONOTONIC_NETWORK_PROBE_FALSE_NEGATIVE = False`
- `ROOT_CONCLUSION = Frozen PPO does not satisfy all pre-registered objective-aligned joint-awareness criteria.`
- `NEXT_RECOMMENDED_DIRECTION = ISOLATE_ACTION_ALIGNED_CREDIT_ASSIGNMENT`

## Interpretation

The branch oracle is a Q^pi-like, frozen-policy-conditional action-value oracle. It forces only the current Global node action and then resumes the same frozen PPO, workload, Network/Compute traces, SafeBatchReorder and sampling-generator stream. It is not Q* and is not a globally optimal scheduler oracle.

Combined states evaluated: 150. PPO mean top1 agreement=0.1133, pairwise concordance=0.5030, rank alignment=0.0012, normalized probability-weighted regret=0.5323. Uniform corresponding values are 0.1193, 0.5000, 0.0000, and 0.5023.

Objective-changing Network shifts: 30; Compute shifts: 30. These tests judge probability movement against the recomputed objective ranking, never against a pre-imposed monotonic feature direction.

Network-only reinterpretation supports old-probe false-negative=False. Combined P99 remains diagnostic evidence from the prior frozen development evaluation; it was not optimized or repaired here.

Frozen Combined-260 tail evidence: Greedy mean P99=0.175809s; PPO horizon-72 replica P99 values=[0.1785415866587084, 0.1870335095485581, 7.895744697053767]; tail problem remains=True.

## Replica and regime evidence

| Replica | Top1 | Pairwise | Rank rho | Probability-weighted normalized regret |
|---:|---:|---:|---:|---:|
| 1 | 0.0769 | 0.4657 | -0.0914 | 0.5795 |
| 2 | 0.1633 | 0.5555 | 0.1302 | 0.4248 |
| 3 | 0.1020 | 0.4899 | -0.0295 | 0.5899 |

The objective landscape was not tie-dominated: median spread=32.986624, minimum spread=1.732661, and OBJECTIVE_INDIFFERENT states=0/150. Queue-tercile pairwise means range from 0.4860 to 0.5263; Batch-availability pairwise means range from 0.5013 to 0.5053. Neither regime family preserves pre-registered positive alignment.

## Objective-aligned state shifts

Combined Network: paired-rho advantage over shuffled=0.0730, 95% CI [-0.0769, 0.2258], improved-action mass change=0.0009, positive replicas=2/3.

Combined Compute: paired-rho advantage over shuffled=-0.0541, 95% CI [-0.1919, 0.0733], improved-action mass change=0.0083, positive replicas=1/3.

## Network-only puzzle

Network-only pairwise mean=0.5502 (CI lower=0.5122) and rank mean=0.1283 (CI lower=0.0293), but regret advantage CI lower=-0.0076 and Network ranking-shift aligned=False. Therefore the full preregistered objective-aligned test does not support classifying the old monotonic 0/3 result as a false negative.

## Scope and stopping point

Queue and Batch are evaluated through real reachable-state strata; queue lists were never edited. Current nominal SLO enters deadlines, completion slack and the frozen objective, but separate SLO causal use is not proven. That requires a future Strict/Nominal/Relaxed SLO experiment.

No weights were trained and no Reward, SLO, observation, normalization, Actor/Critic, CT-GAE, optimizer, topology, workload, trace, Batch, SafeReorder or simulator semantics were modified.
