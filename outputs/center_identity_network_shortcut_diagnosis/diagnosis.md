# Center Identity / Randomized Network Baseline Diagnosis

## Final verdict

- `CENTER_IDENTITY_INFERABLE_FROM_STATIC_FEATURES = False`
- `COUNTERFACTUAL_NETWORK_FEATURES_CONSISTENT = True`
- `CENTER_SHORTCUT_CONFIRMED = False`
- `DYNAMIC_NETWORK_RESIDUAL_USED = True`
- `CENTER_BASELINE_DOMINATES_DYNAMIC_NETWORK = False`
- `MULTIPLE_POLICY_SOLUTIONS_FOUND = False`
- `REPLICA1_NETWORK_FOLLOWING = True`
- `REPLICA2_NETWORK_FOLLOWING = False`
- `REPLICA3_NETWORK_FOLLOWING = False`
- `ROOT_CAUSE_CONFIDENCE = LOW`
- `NEXT_RECOMMENDED_DIRECTION = ISOLATE_ACTOR_CRITIC_GRADIENT_CLIPPING`

## 1. Actual Network decomposition

The simulator consumes an absolute step trace. Configured baselines are C1=5 ms, C2=15 ms,
C3=30 ms; the affected Center is overwritten by `baseline + 20 ms` during disturbance and returns
to baseline afterward. The exact diagnostic decomposition is therefore
`dynamic_residual = current_delay - configured_baseline`. No additive model beyond the actual trace
semantics was assumed.

## 2. Can Center/Node be identified without current Network?

                                  probe      classifier                                      retained_features  train_seed_count  test_seed_count  train_samples  test_samples  train_accuracy  test_accuracy  majority_class_baseline  shared_actor_can_access_row_slot
             center_from_static_content  linear_softmax gpu_A100|gpu_T4|t1|t4|t4_per_task|batch_compute_saving                 2                1           5400          2700        0.444444       0.444444                 0.333333                             False
               node_from_static_content  linear_softmax gpu_A100|gpu_T4|t1|t4|t4_per_task|batch_compute_saving                 2                1           5400          2700        0.222222       0.222222                 0.111111                             False
node_from_external_row_slot_upper_bound identity_lookup                                      external row slot                 2                1           5400          2700        1.000000       1.000000                 0.111111                             False

The shared Actor receives stable content `gpu_A100|gpu_T4|t1|t4|t4_per_task|batch_compute_saving`, but not the external row
slot as a feature. Center test accuracy=44.44%; Node test accuracy=22.22%.
Therefore `CENTER_IDENTITY_INFERABLE_FROM_STATIC_FEATURES=False`. The external row slot
would identify Node perfectly, but the shared node scorer is permutation-equivariant and cannot
read that slot; it is reported only as an upper bound.

## 3. Are counterfactual observations internally consistent?

Consistency audit rows=54; all four Network-dependent channels were recomputed:
`network_delay`, `estimated_network_time`, `estimated_fifo_completion_slack`, and
`estimated_batch_completion_slack`. All reconstruction errors are below 1e-6, so
`COUNTERFACTUAL_NETWORK_FEATURES_CONSISTENT=True`.

## 4. Does preference follow reassigned baseline?

 replica  baseline_network_following_fraction  center_identity_sticking_fraction  center_rank_preserved_fraction  mean_abs_baseline_probability_movement  dynamic_residual_following_fraction  mean_abs_residual_probability_movement  network_following  identity_sticking
       1                             0.973148                           0.026852                        0.570648                                0.199556                             1.000000                                0.217481               True              False
       2                             0.402037                           0.597963                        0.820000                                0.051654                             0.418994                                0.064068              False              False
       3                             0.518241                           0.481759                        0.744259                                0.070624                             0.494413                                0.083230              False              False

Across complete 3! baseline permutations, Network-following fraction=63.11% and
identity-sticking fraction=36.89%. Mean absolute Center probability movement is
0.107278. `center_baseline_permutation.csv` retains state-level movements by replica,
Center, task type, and permutation.

## 5. Equalized baseline

 replica center_id  mean_probability_movement  mean_absolute_probability_movement  rank_preserved_fraction
       1        C1                  -0.157261                            0.157261                 0.694444
       1        C2                  -0.007706                            0.057002                 0.776667
       1        C3                   0.164967                            0.164967                 0.641111
       2        C1                   0.023300                            0.040844                 0.882222
       2        C2                  -0.001830                            0.008620                 0.895556
       2        C3                  -0.021470                            0.042129                 0.850000
       3        C1                   0.010270                            0.055953                 0.817778
       3        C2                  -0.000783                            0.012620                 0.847778
       3        C3                  -0.009487                            0.058068                 0.766667

Equalizing all baselines to the median removes the fixed low/medium/high network cue while preserving
the original residual. Rank-preservation and probability movements show whether the original Center
preference weakens; this is frozen inference, not benchmark performance.

## 6. Dynamic residual utilization

Residual-swap direction fraction=63.78%; mean absolute Center probability movement
is 0.121593. Thus `DYNAMIC_NETWORK_RESIDUAL_USED=True` and
`CENTER_BASELINE_DOMINATES_DYNAMIC_NETWORK=False`.

## 7. Replica consistency

Replica classifications above directly test the earlier hypothesis that Replica 1 is Network-aware
while Replicas 2/3 use a shortcut. `MULTIPLE_POLICY_SOLUTIONS_FOUND=False`. The classification
requires >60% correct movement for Network-following and <40% for identity-sticking; intermediate
replicas are left mixed rather than forced into a class.

## 8. Actor scores and paired frozen rollouts

`actor_score_rank_response.csv` contains original, all non-identity baseline permutations,
equalization and residual swaps for representative real states, including raw logits,
probabilities and ranks. Paired frozen rollout deltas are diagnostic only:

                 row_type replica environment_seed                 mode  slo_goodput  violation_rate  p99_e2e  mean_queue_wait  mean_queue_depth  delta_slo_goodput_mean  delta_slo_goodput_ci95  delta_violation_rate_mean  delta_violation_rate_ci95  delta_p99_e2e_mean  delta_p99_e2e_ci95  delta_mean_queue_wait_mean  delta_mean_queue_wait_ci95  delta_mean_queue_depth_mean  delta_mean_queue_depth_ci95
aggregate_delta_vs_normal     ALL              ALL baseline_permutation          NaN             NaN      NaN              NaN               NaN                1.466667                6.164963                  -0.005717                   0.023685            1.418264            1.617673                    0.271412                    0.343789                     3.042217                     4.069154
aggregate_delta_vs_normal     ALL              ALL   equalized_baseline          NaN             NaN      NaN              NaN               NaN               -5.172222               12.370245                   0.019760                   0.047512            1.400145            1.498242                    0.353350                    0.366384                     5.740278                     5.881983

These counterfactual observations are not formal environments and no performance superiority claim
is made.

## 9. Does this directly support the prior shortcut hypothesis?

`CENTER_SHORTCUT_CONFIRMED=False` with confidence `LOW`. Static non-Network
content inferability, baseline permutations, equalization, residual swaps and replica separation are
reported independently. Failure to follow a counterfactual Network value is diagnostic evidence of
reliance on the unchanged state/identity proxy; it is not formal causal proof of training dynamics.

## 10. Next direction and stop

`NEXT_RECOMMENDED_DIRECTION=ISOLATE_ACTOR_CRITIC_GRADIENT_CLIPPING`.

No PPO was retrained. No topology, observation, Reward, optimizer, clipping, LR, entropy, simulator,
Batch profile, workload or Local Controller was modified. No 280/300, formal evaluation, MSL,
attention/GNN, Network bonus or counterfactual-credit mechanism was run.
