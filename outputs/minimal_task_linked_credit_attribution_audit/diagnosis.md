# Minimal Task-Linked Action Credit Attribution Audit

## Final verdict

- `STATE_MATCH_EXACT = True`
- `OWN_TASK_CREDIT_VALID = True`
- `OWN_TASK_SIGN_ACCURACY = 0.508888888888889`
- `OWN_TASK_PAIRWISE_CONCORDANCE = 0.5378779760263025`
- `OWN_TASK_SPEARMAN = 0.07886252868522442`
- `LOCAL_COUNTERFACTUAL_VALID = True`
- `LOCAL_SIGN_ACCURACY = 0.502962962962963`
- `LOCAL_PAIRWISE_CONCORDANCE = 0.5417519441812038`
- `LOCAL_SPEARMAN = 0.08092421359426263`
- `LOCAL_PAIRWISE_IMPROVEMENT_OVER_OWN = 0.003873968154901264`
- `LOCAL_PAIRWISE_IMPROVEMENT_CI95_LOW = -0.01969676845391855`
- `LOCAL_PAIRWISE_IMPROVEMENT_CI95_HIGH = 0.027704529118334886`
- `TASK_TYPE_DEPENDENCE = Inconclusive`
- `BATCH_EXTERNALITY_MATERIAL = Inconclusive`
- `QUEUE_EXTERNALITY_MATERIAL = Inconclusive`
- `NETWORK_EFFECT_CAPTURED_BY_OWN_TASK = Inconclusive`
- `COMPUTE_EFFECT_CAPTURED_BY_OWN_TASK = Inconclusive`
- `MINIMUM_REQUIRED_ATTRIBUTION_SCOPE = INCONCLUSIVE`
- `PRIMARY_CLASSIFICATION = INCONCLUSIVE`
- `ROOT_CAUSE_CONFIDENCE = MEDIUM`
- `NEXT_RECOMMENDED_DIRECTION = EXPAND_ATTRIBUTION_AUDIT_SAMPLE_ONLY`
- `OWN_POSITIVE_REPLICAS = 3`
- `LOCAL_IMPROVED_REPLICAS = 1`

## Attribution-level evidence

| Level | Sign | Pairwise | Pairwise 95% CI | Spearman | Top1 | Normalized regret |
|---|---:|---:|---:|---:|---:|---:|
| OWN_TASK | 0.5089 | 0.5379 | [0.5156, 0.5632] | 0.0789 | 0.0667 | 0.5195 |
| LOCAL_COUNTERFACTUAL | 0.5030 | 0.5418 | [0.5172, 0.5663] | 0.0809 | 0.1667 | 0.5214 |
| FULL_COUNTERFACTUAL | 1.0000 | 1.0000 | [1.0000, 1.0000] | 1.0000 | 1.0000 | 0.0000 |

## Incremental attribution

Local minus Own pairwise=0.0039, 95% CI [-0.0197, 0.0277]. The remaining Local-to-Full pairwise gap is 0.4582.

Own-task holding is reconstructed exactly from the simulator definition: every measurement-eligible unfinished task contributes one unit from arrival (the routing decision occurs at that same timestamp) until finish. `batch_wait=0` records the frozen no-active-wait semantics; actual delivered-queue wait is retained separately as `compute_queue_wait`.

The local counterfactual uses the same initial state, CRN future policy, disturbance trace, Node and physical window. Historical backlog therefore appears in both the chosen and policy-weighted alternative branches and is differenced rather than attributed wholesale to the current action.

## Relation to Final Joint Scheduling Goal

This audit does not convert the system into selfish per-task routing. It identifies the minimum action-attribution scope needed to learn the joint Network + Compute + Queue + Batch + SLO Node value: own task, task plus Node-local externality, or the full counterfactual system effect. It does not redefine the project as general credit-assignment theory. No PPO training, optimizer step, Reward/SLO/model/state/GAE/simulator/Batch/workload/topology change or tail repair was performed.
