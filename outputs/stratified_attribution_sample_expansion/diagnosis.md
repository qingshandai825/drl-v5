# Stratified Attribution Sample Expansion Audit

## Final verdict

- `LEGACY_STATE_MATCH_EXACT = True`
- `OWN_IMPLEMENTATION_EQUIVALENT = True`
- `LOCAL_IMPLEMENTATION_EQUIVALENT = True`
- `TOTAL_STATE_COUNT = 600`
- `STATE_COUNT_PER_REPLICA = 200 / 200 / 200`
- `HIGH_BATCH_STATE_COUNT = 290`
- `HIGH_QUEUE_STATE_COUNT = 347`
- `NETWORK_TRADEOFF_STATE_COUNT = 283`
- `COMPUTE_TRADEOFF_STATE_COUNT = 259`
- `HIGH_COUPLING_STATE_COUNT = 349`
- `OWN_OVERALL_PAIRWISE = 0.5488431329357294`
- `LOCAL_OVERALL_PAIRWISE = 0.5388981762907853`
- `LOCAL_OVERALL_IMPROVEMENT = -0.009944956644943966`
- `LOCAL_OVERALL_IMPROVEMENT_CI95 = [-0.020681466770061788, 0.0014236774341934034]`
- `OWN_OVERALL_SPEARMAN = 0.1159868887482458`
- `LOCAL_OVERALL_SPEARMAN = 0.08598292664607265`
- `HIGH_BATCH_LOCAL_GAIN = -0.007722428574355553`
- `HIGH_QUEUE_LOCAL_GAIN = -0.014391009388042783`
- `NETWORK_TRADEOFF_LOCAL_GAIN = -0.013253653203767528`
- `COMPUTE_TRADEOFF_LOCAL_GAIN = -0.01723017531841061`
- `HIGH_COUPLING_LOCAL_GAIN = -0.011888915670729257`
- `LOCAL_IMPROVED_REPLICA_COUNT = 1`
- `BATCH_EXTERNALITY_MATERIAL = False`
- `QUEUE_EXTERNALITY_MATERIAL = False`
- `NETWORK_TRADEOFF_REQUIRES_LOCAL = False`
- `COMPUTE_TRADEOFF_REQUIRES_LOCAL = False`
- `HIGH_COUPLING_REQUIRES_LOCAL = False`
- `MINIMUM_REQUIRED_ATTRIBUTION_SCOPE = FULL_COUNTERFACTUAL`
- `PRIMARY_CLASSIFICATION = FULL_COUNTERFACTUAL_INFORMATION_REQUIRED`
- `ROOT_CAUSE_CONFIDENCE = HIGH`
- `NEXT_RECOMMENDED_DIRECTION = TRAIN_COUNTERFACTUAL_ACTION_VALUE_CREDIT_ESTIMATOR`

## Overall evidence

| Credit | Pairwise | 95% CI | Spearman | Sign | Regret |
|---|---:|---:|---:|---:|---:|
| OWN_TASK | 0.5488 | [0.5376, 0.5611] | 0.1160 | 0.5174 | 0.4584 |
| LOCAL_COUNTERFACTUAL | 0.5389 | [0.5279, 0.5499] | 0.0860 | 0.5119 | 0.4779 |
| FULL_COUNTERFACTUAL | 1.0000 | [1.0000, 1.0000] | 1.0000 | 1.0000 | 0.0000 |

## Regime-level incremental evidence

| Regime | States | Local − Own pairwise | 95% CI |
|---|---:|---:|---:|
| ALL | 600 | -0.0099 | [-0.0207, 0.0014] |
| CONTROL | 175 | -0.0179 | [-0.0392, 0.0034] |
| HIGH_BATCH | 290 | -0.0077 | [-0.0241, 0.0077] |
| HIGH_QUEUE | 347 | -0.0144 | [-0.0289, 0.0003] |
| NETWORK_TRADEOFF | 283 | -0.0133 | [-0.0282, 0.0025] |
| COMPUTE_TRADEOFF | 259 | -0.0172 | [-0.0359, -0.0001] |
| HIGH_COUPLING | 349 | -0.0119 | [-0.0261, 0.0030] |

## Replica consistency

| Replica | Local − Own pairwise | 95% CI |
|---:|---:|---:|
| 1 | -0.0022 | [-0.0249, 0.0202] |
| 2 | 0.0049 | [-0.0114, 0.0212] |
| 3 | -0.0326 | [-0.0506, -0.0123] |

## Interpretation

All states are real reachable Combined-260 decisions. The original 150 states are retained exactly. Thresholds come from the full 19,137-decision empirical census, and all nine actions use the same frozen branch replay, CRN, disturbances and future policy.

The engineering gates are interpreted together with effect size, bootstrap uncertainty, replica consistency and regime consistency; the verdict is not based on a 0.599/0.601 discontinuity.

## Relation to Final Joint Scheduling Goal

This expansion is the final attribution-scope check for states that jointly expose Network + Compute + Queue + Batch + SLO trade-offs. It does not indefinitely broaden credit-assignment research and does not change training.

Task-only and Node-local attribution diagnosis ends here. The single next stage is TRAIN_COUNTERFACTUAL_ACTION_VALUE_CREDIT_ESTIMATOR.

No PPO training, optimizer step, Reward/SLO/state/model/GAE/normalization/simulator/Network/Compute/Queue/Batch/workload/topology change, counterfactual-Q training, tail repair, MSL or benchmark sweep was performed.
