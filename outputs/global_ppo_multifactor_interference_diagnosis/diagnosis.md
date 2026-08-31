# Global PPO Multi-Factor Interference Diagnosis

## Verdict

- `SCENARIO_SEMANTICS_CORRECT = True`
- `NETWORK_ONLY_AWARENESS_REPRODUCIBLE = False`
- `COMPUTE_ONLY_AWARENESS_REPRODUCIBLE = True`
- `COMBINED_NETWORK_AWARENESS_REPRODUCIBLE = False`
- `COMBINED_COMPUTE_AWARENESS_REPRODUCIBLE = True`
- `QUEUE_AWARENESS_RETAINED = True`
- `BATCH_AWARENESS_RETAINED = True`
- `MULTIFACTOR_INTERFERENCE_SUPPORTED = False`
- `GENERAL_DYNAMIC_FEATURE_INTERFERENCE = False`
- `NETWORK_INTRINSIC_LEARNING_DIFFICULTY = True`
- `MIXED_SCENARIO_TRAINING_INTERFERENCE = False`
- `NETWORK_AWARENESS_ASSOCIATED_WITH_TAIL_FAILURE = INCONCLUSIVE`
- `ROOT_CAUSE_CONFIDENCE = HIGH`
- `NEXT_RECOMMENDED_DIRECTION = DIAGNOSE_NETWORK_DELAYED_CREDIT`

## 1. Frozen design and scenario semantics

All three groups use the same topology, workload, SafeBatchReorderHeuristic, reward, CT-GAE,
observation, normalization, node-wise Actor, Critic, joint clipping, shared Adam, hyperparameters,
260 tasks/s rate, 72-rollout horizon, initialization seeds and paired workload/disturbance seeds.
Only the scenario passed to rollout collection differs. The semantic audit passed before training.

## 2. Replica-level feature classification

| scenario | replica | network_mean_delta | natural_network_delta | NETWORK_FOLLOWING | compute_mean_delta | COMPUTE_FOLLOWING | QUEUE_FOLLOWING | BATCH_FOLLOWING |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| network | 1 | 0.062262 | 0.010862 | False | 0.083441 | nan | True | True |
| network | 2 | 0.034746 | -0.019353 | False | 0.090689 | nan | True | True |
| network | 3 | 0.010831 | -0.015788 | False | 0.061240 | nan | True | True |
| compute | 1 | -0.005376 | nan | nan | -0.102648 | True | True | True |
| compute | 2 | 0.106131 | nan | nan | -0.072958 | True | True | True |
| compute | 3 | 0.017014 | nan | nan | -0.065055 | True | True | True |
| combined | 1 | -0.019397 | 0.012731 | False | -0.088213 | True | True | True |
| combined | 2 | 0.027878 | 0.073033 | False | -0.090551 | True | True | True |
| combined | 3 | 0.037020 | 0.017848 | False | -0.063797 | True | True | True |

Network-following replicas: NETWORK_ONLY=0/3, COMBINED=0/3.
Compute-following replicas: COMPUTE_ONLY=3/3, COMBINED=3/3.
Reproducibility requires a clear majority (at least 2/3) and Network additionally requires both the
paired in-distribution probe and stratified natural-trajectory response to agree.

## 3. Horizon and feature trend

| training_scenario | horizon | test | mean_delta | correct_fraction |
| --- | --- | --- | --- | --- |
| combined | 24 | batch | 0.012096 | 0.574074 |
| combined | 24 | compute | -0.049653 | 1.000000 |
| combined | 24 | network | 0.005852 | 0.555556 |
| combined | 24 | queue | -0.014701 | 1.000000 |
| combined | 48 | batch | 0.080124 | 0.888889 |
| combined | 48 | compute | -0.074845 | 1.000000 |
| combined | 48 | network | 0.016698 | 0.333333 |
| combined | 48 | queue | -0.040475 | 1.000000 |
| combined | 72 | batch | 0.272799 | 1.000000 |
| combined | 72 | compute | -0.080854 | 1.000000 |
| combined | 72 | network | 0.015167 | 0.333333 |
| combined | 72 | queue | -0.063576 | 1.000000 |
| compute | 24 | batch | 0.026765 | 0.574074 |
| compute | 24 | compute | -0.020639 | 0.648148 |
| compute | 24 | network | 0.009401 | 0.314815 |
| compute | 24 | queue | -0.004734 | 0.740741 |
| compute | 48 | batch | 0.112749 | 0.666667 |
| compute | 48 | compute | -0.045466 | 0.851852 |
| compute | 48 | network | 0.035614 | 0.259259 |
| compute | 48 | queue | -0.035961 | 1.000000 |
| compute | 72 | batch | 0.187619 | 1.000000 |
| compute | 72 | compute | -0.080220 | 1.000000 |
| compute | 72 | network | 0.039256 | 0.222222 |
| compute | 72 | queue | -0.060479 | 1.000000 |
| network | 24 | batch | 0.002262 | 0.240741 |
| network | 24 | compute | 0.016107 | 0.092593 |
| network | 24 | network | -0.004183 | 0.629630 |
| network | 24 | queue | -0.021261 | 1.000000 |
| network | 48 | batch | 0.088705 | 0.814815 |
| network | 48 | compute | 0.080420 | 0.000000 |
| network | 48 | network | 0.023433 | 0.259259 |
| network | 48 | queue | -0.071607 | 1.000000 |
| network | 72 | batch | 0.188027 | 1.000000 |
| network | 72 | compute | 0.078457 | 0.000000 |
| network | 72 | network | 0.035947 | 0.259259 |
| network | 72 | queue | -0.083147 | 1.000000 |

Queue and Batch are controls. Multi-factor interference is supported only if Network is reproducible
in NETWORK_ONLY, loses reproducibility in COMBINED, while Combined Compute/Queue/Batch remain
reproducible. If NETWORK_ONLY itself fails, the result is classified as intrinsic Network-learning
difficulty rather than feature competition.

## 4. Development performance (diagnostic, not success criterion)

| scenario | policy | slo_goodput_mean | violation_rate_mean | p99_e2e_mean | mean_queue_wait_mean | mean_queue_depth_mean | horizon |
| --- | --- | --- | --- | --- | --- | --- | --- |
| network | batch_aware_greedy | 245.830000 | 0.056999 | 0.137789 | 0.030334 | 0.878382 | nan |
| compute | batch_aware_greedy | 227.870000 | 0.125824 | 0.162583 | 0.037652 | 1.090778 | nan |
| combined | batch_aware_greedy | 219.420000 | 0.158141 | 0.175809 | 0.037709 | 1.092707 | nan |
| combined | ppo | 214.983333 | 0.175140 | 2.753773 | 0.538949 | 11.989313 | 72.000000 |
| compute | ppo | 244.520000 | 0.062017 | 0.177842 | 0.028877 | 0.836041 | 72.000000 |
| network | ppo | 257.900000 | 0.010580 | 0.146793 | 0.020411 | 0.591191 | 72.000000 |

All PPO values use five matched development traces per replica; the baseline uses the same five
traces. Performance is not used alone to infer feature awareness or causality.

## 5. Network-awareness / tail association

| row_type | metric | samples | pearson_r | pearson_p | spearman_r | spearman_p |
| --- | --- | --- | --- | --- | --- | --- |
| correlation | p99_e2e | 18 | -0.185595 | 0.508625 | 0.091847 | 0.717814 |
| correlation | mean_queue_wait | 18 | -0.186868 | 0.503475 | 0.261094 | 0.292985 |
| correlation | mean_queue_depth | 18 | -0.180183 | 0.528674 | 0.261094 | 0.292985 |
| correlation | violation_rate | 18 | 0.105433 | 0.672566 | 0.190918 | 0.448178 |
| correlation | slo_goodput | 18 | -0.105147 | 0.673766 | -0.190918 | 0.448178 |

The association uses 18 scenario×replica×checkpoint observations from NETWORK_ONLY and COMBINED,
after averaging each checkpoint over its five development seeds. It is diagnostic correlation, not
counterfactual evidence. The tri-state verdict requires at least two of P99, queue wait and queue
depth to show a strong statistically supported direction; otherwise it remains INCONCLUSIVE.

## 6. Curriculum question and conclusion

Historical mixed-scenario Dynamic Network awareness was False. Scenario-isolated
Combined would support mixed-curriculum interference only if it now becomes reproducible. The
reported next direction follows the mutually exclusive decision rules above.

No reward, observation, normalization, architecture, optimizer, clipping, LR, entropy, simulator,
workload, topology, SLO, Batch profile or local-controller mechanism was changed. No 280/300/320,
formal frozen test, MSL, Network bonus, tail penalty, attention/GNN or counterfactual mechanism was
run. The experiment stops here.
