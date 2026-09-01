# Counterfactual Action-Value Credit Estimator Training and Held-out Validation

## Final verdict

- `STATE_DATASET_VALID = True`
- `FEATURE_LEAKAGE_AUDIT = PASS`
- `STATE_SPLIT_LEAKAGE = False`
- `ACTION_SIBLING_LEAKAGE = False`
- `TRACE_LEVEL_SPLIT_AVAILABLE = True`
- `TRACE_SPLIT_LEAKAGE = False`
- `TRAIN_STATE_COUNT = 360`
- `VALIDATION_STATE_COUNT = 120`
- `TEST_STATE_COUNT = 120`
- `TRAIN_ACTION_LABEL_COUNT = 3240`
- `VALIDATION_ACTION_LABEL_COUNT = 1080`
- `TEST_ACTION_LABEL_COUNT = 1080`
- `ESTIMATOR_TEST_PAIRWISE = 0.5043838291338292`
- `ESTIMATOR_TEST_PAIRWISE_CI95 = [0.4811023394633689, 0.5281613107616784]`
- `ESTIMATOR_TEST_SPEARMAN = 0.0096334367150656`
- `ESTIMATOR_TEST_TOP1 = 0.125`
- `ESTIMATOR_TEST_SIGN_ACCURACY = 0.525`
- `ESTIMATOR_TEST_FALSE_REINFORCEMENT = 0.4817001180637544`
- `ESTIMATOR_TEST_FALSE_SUPPRESSION = 0.4506437768240343`
- `ESTIMATOR_TEST_NORMALIZED_REGRET = 0.4668188536806628`
- `OWN_TASK_TEST_PAIRWISE = 0.4990178114369291`
- `LOCAL_TEST_PAIRWISE = 0.521519979747921`
- `FROZEN_PPO_TEST_PAIRWISE = 0.4890401224592401`
- `HIGH_BATCH_TEST_PAIRWISE = 0.4923406332229862`
- `HIGH_QUEUE_TEST_PAIRWISE = 0.501574515449948`
- `NETWORK_TRADEOFF_TEST_PAIRWISE = 0.5253832183927942`
- `COMPUTE_TRADEOFF_TEST_PAIRWISE = 0.5047852100075917`
- `HIGH_COUPLING_TEST_PAIRWISE = 0.5079978282150228`
- `ESTIMATOR_SEED_STABLE = False`
- `REPLICA_GENERALIZATION = False`
- `REGIME_GENERALIZATION = False`
- `ESTIMATOR_GATE_PASS = False`
- `FINAL_CLASSIFICATION = ESTIMATOR_SIGNAL_NOT_LEARNABLE_FROM_CURRENT_STATE`
- `ROOT_CAUSE_CONFIDENCE = HIGH`
- `NEXT_RECOMMENDED_DIRECTION = AUDIT_OBSERVABLE_STATE_SUFFICIENCY_FOR_COUNTERFACTUAL_VALUE`
- `SELECTED_ESTIMATOR_SEED = 72002`
- `NORMALIZED_TEST_RMSE = 1.195878053733266`
- `ESTIMATOR_GLOBAL_TEST_RMSE = 213.72584298827792`
- `ZERO_BASELINE_TEST_RMSE = 213.62727911844374`
- `RMSE_GAIN_OVER_ZERO = -0.0985638698341802`

## Held-out estimator performance

| Pairwise | 95% CI | Spearman | Top1 | Sign | Normalized regret | MAE | RMSE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5044 | [0.4811, 0.5282] | 0.0096 | 0.1250 | 0.5250 | 0.4668 | 83.6169 | 106.3953 |

Table MAE/RMSE average per-state nine-action errors. The collapse classification uses all action labels globally: estimator RMSE=213.7258, zero-prediction RMSE=213.6273, gain=-0.0986.

## Replica generalization

| Replica | States | Pairwise | 95% CI | Spearman | Regret |
|---:|---:|---:|---:|---:|---:|
| 1 | 43 | 0.4807 | [0.4464, 0.5180] | -0.0520 | 0.4893 |
| 2 | 39 | 0.5453 | [0.5042, 0.5849] | 0.1242 | 0.3734 |
| 3 | 38 | 0.4892 | [0.4515, 0.5294] | -0.0382 | 0.5373 |

## Regime generalization

| Regime | States | Pairwise | Spearman | Top1 | Regret |
|---|---:|---:|---:|---:|---:|
| CONTROL | 36 | 0.5069 | 0.0261 | 0.0556 | 0.4843 |
| HIGH_BATCH | 50 | 0.4923 | -0.0364 | 0.1400 | 0.4805 |
| HIGH_QUEUE | 68 | 0.5016 | -0.0013 | 0.1471 | 0.4742 |
| NETWORK_TRADEOFF | 43 | 0.5254 | 0.0504 | 0.1628 | 0.4088 |
| COMPUTE_TRADEOFF | 41 | 0.5048 | 0.0085 | 0.0488 | 0.4142 |
| HIGH_COUPLING | 65 | 0.5080 | 0.0099 | 0.1231 | 0.4322 |

## Held-out baselines

| Method | Pairwise | Spearman | Regret | Sign |
|---|---:|---:|---:|---:|
| ESTIMATOR | 0.5044 | 0.0096 | 0.4668 | 0.5250 |
| OWN_TASK | 0.4990 | -0.0126 | 0.5642 | 0.4778 |
| LOCAL_COUNTERFACTUAL | 0.5215 | 0.0418 | 0.5236 | 0.5093 |
| FROZEN_PPO | 0.4890 | -0.0270 | 0.5681 | 0.5037 |
| UNIFORM_RANDOM | 0.5000 | 0.0000 | 0.5069 | 0.0000 |

## Initialization stability

| Seed | Best validation loss | Pairwise | Spearman | Top1 | Regret |
|---:|---:|---:|---:|---:|---:|
| 72001 | 0.058754 | 0.5228 | 0.0474 | 0.1167 | 0.4706 |
| 72002 | 0.058292 | 0.5044 | 0.0096 | 0.1250 | 0.4668 |
| 72003 | 0.058683 | 0.5187 | 0.0528 | 0.1250 | 0.4668 |

## Leakage and split interpretation

The 600 states were split as 360/120/120 at state-group level. All nine sibling actions remain together. Full trajectory grouping is incompatible with a 60/20/20 split and three-replica held-out reporting because only nine replica-seed trajectories exist. Therefore trace control uses contiguous local components: within each replica+seed, selected states connected by consecutive decision gaps <= 32 cannot cross splits. The saved audit confirms no such adjacent-component leakage.

The estimator input is reconstructed only from routing-time raw node state using the current PPO encoder normalization. Frozen-Actor logit reconstruction verifies semantic equivalence. Oracle J/A, finish/deadline outcomes and every future state are labels only and never enter the feature tensor.

The engineering gates are interpreted with effect size, bootstrap uncertainty, replica consistency, regime consistency and initialization stability rather than a mechanical 0.599/0.601 cutoff.

## Relation to Final Joint Scheduling Goal

The estimator is not a scheduling policy. Global PPO Actor remains responsible for Task-to-Node decisions. The estimator's only prospective role is to supply action-specific Joint Node Value credit from the observable Network + Compute + Queue + Batch + SLO state.

Labels come from Full Counterfactual branches that change only the current Node action while preserving the future stochastic trace and frozen policy. No PPO training or integration is performed in this experiment.

The gate did not pass. No PPO integration is allowed; the single next direction is AUDIT_OBSERVABLE_STATE_SUFFICIENCY_FOR_COUNTERFACTUAL_VALUE.

No PPO optimizer step, online estimator update, policy-estimator joint training, Reward/SLO/observation/Actor/Critic/GAE/simulator/Network/Compute/Queue/Batch/workload/topology change, P99 repair, MSL or formal benchmark was performed.
