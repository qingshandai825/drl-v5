# Credit-to-Update Alignment Audit

## Verdict

- `STATE_MATCH_EXACT = True`
- `ORACLE_CENTERED_CREDIT_VALID = True`
- `RAW_GAE_CREDIT_DIRECTION_ALIGNED = Inconclusive`
- `TRAINING_CREDIT_DIRECTION_ALIGNED = False`
- `ADVANTAGE_NORMALIZATION_SIGN_FLIP_MATERIAL = True`
- `FALSE_REINFORCEMENT_MATERIAL = True`
- `FALSE_SUPPRESSION_MATERIAL = False`
- `HIGH_REGRET_ACTIONS_FALSELY_REINFORCED = True`
- `ACTUAL_ACTOR_GRADIENT_OBJECTIVE_ALIGNED = Inconclusive`
- `REPLICA2_CREDIT_BETTER_THAN_REPLICA3 = Inconclusive`
- `CREDIT_TO_UPDATE_MISALIGNMENT_CONFIRMED = True`
- `NEXT_RECOMMENDED_DIRECTION = DESIGN_MINIMAL_ACTION_ALIGNED_CREDIT_MECHANISM`

## Evidence chain

1. **RAW_GAE_CREDIT** is CT-GAE output before rollout normalization.
2. **TRAINING_CREDIT** is the exact full-rollout population-std normalization used by `GlobalBatchAwarePPOTrainer.update`: `(adv - mean) / (std + 1e-8)`.
3. **ACTUAL_POLICY_GRADIENT** is the chosen-logit update direction from the frozen first-pass PPO Actor loss: clipped policy surrogate minus the configured entropy coefficient times policy entropy. `optimizer.step()` was never called. The Critic has separate parameters, so value loss does not affect the chosen Actor logit.

The 150 prior Combined-260 states were recovered exactly. Raw GAE sign accuracy=0.4667 with 95% CI [0.3867, 0.5467]. Training-credit accuracy=0.4133 with CI [0.3333, 0.4933].

Conditional false reinforcement=0.7000; conditional false suppression=0.4571; normalization sign-flip rate=0.4400.

For top-10% regret actions, positive training-credit rate=0.8000, CI [0.6000, 1.0000].

The gradient audit used 90 states ({1: 30, 2: 30, 3: 30}). Mean ratio=1.00000000; clipping-zero count=0. Gradient direction accuracy=0.4556, CI [0.3556, 0.5556].

The actual chosen-logit update followed the normalized training-credit direction in 0.9889 of non-zero audited gradients, CI [0.9667, 1.0000]. Thus false reinforcement in TRAINING_CREDIT is transmitted to the first-pass Actor policy gradient rather than being corrected by clipping.

## Replica 2 versus Replica 3

Training-credit sign accuracy: replica2=0.4490, replica3=0.4082; difference=0.0408, bootstrap CI [-0.1633, 0.2449]. This is an association audit only and does not establish that credit quality caused replica3's P99 tail.

## Interpretation and limits

The oracle reference is `expected_J - J(chosen)` from the previously validated 9-action Q^pi-like frozen-policy-conditional branch landscape. It is not Q* and is never used for training.

Because the frozen checkpoint is used as both old and current policy, this gradient audit measures the first-pass on-policy surrogate direction (ratio approximately one). It cannot diagnose clipping after earlier minibatch optimizer steps; historical pre-update model snapshots were not available. No similar states were substituted for an unmatched state.

No training, optimizer step, Reward/SLO/GAE/normalization/PPO loss/model/simulator/Batch change, tail repair, higher-rate run, formal benchmark or MSL was performed.
