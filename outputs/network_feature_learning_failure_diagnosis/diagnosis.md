# Network Feature Learning Failure Diagnosis

## Final verdict

- `NETWORK_INPUT_PIPELINE_BUG = False`
- `NETWORK_FEATURE_SCALE_HEALTHY = True`
- `NETWORK_FEATURE_UNDERUSED = True`
- `NODE_CENTER_SHORTCUT_LEARNING = True`
- `NETWORK_GRADIENT_SUPPRESSED = False`
- `NETWORK_ADVANTAGE_SIGNAL_WEAK = False`
- `JOINT_GRADIENT_CLIPPING_SUPPRESSES_ACTOR = True`
- `ROOT_CAUSE_IDENTIFIED = True`
- `PRIMARY_ROOT_CAUSE = NODE_CENTER_SHORTCUT_LEARNING`
- `SECONDARY_ROOT_CAUSE = SHARED_OPTIMIZER_OR_GRADIENT_CLIPPING`
- `NEXT_RECOMMENDED_DIRECTION = Run one isolated frozen center-identifiability/randomized-network-baseline diagnostic before changing optimizer or Reward.`

## 1. Stage A — confirmed input-pipeline audit

The audit contains 900 rows (100 real TASK_ARRIVAL states × 9 nodes). Simulator current
delay, raw observation, Batch-aware observation, encoder raw value, Actor feature index 5
(`network_delay`) and index 25 (`estimated_network_time`) match exactly; maximum observed mapping
error is 0.000e+00. No stale value, Node/Center mapping error,
overwrite, duplicate assignment, or seconds/milliseconds mismatch was found.

`NETWORK_INPUT_PIPELINE_BUG=False` is a confirmed implementation result.

## 2. Stage B — scaling and duplication

Network raw std is 0.012319s and normalized std is 0.246380; zero
fraction is 0.00% and upper clipping fraction is
4.44%. The normalized std is comparable to queue/backlog/Batch
features, so `NETWORK_FEATURE_SCALE_HEALTHY=True`.

Network has two direct channels plus two completion-slack derived channels. Queue/backlog is also
duplicated: `committed_backlog` and `estimated_queue_time` are numerically identical in this
encoder. The duplication table documents this representation bias, but does not prove causality.

## 3. Stages C–D — frozen Actor reliance

Frozen in-support perturbation (Network uses real P5/P95 low/high support):

                          mean_absolute_logit_change  mean_absolute_probability_change  mean_policy_kl
feature                                                                                               
batch                                       1.082737                          0.099698        0.146063
completion_slack_derived                    1.509613                          0.088334        0.094514
compute                                     0.330862                          0.015345        0.002674
network                                     0.239690                          0.019790        0.004682
queue                                       1.044803                          0.064706        0.041542

Permutation diagnostic:

                          action_agreement  mean_policy_kl  node_fraction_l1_change  center_fraction_l1_change
feature                                                                                                       
batch                             0.404815        1.548548                 0.195556                   0.115556
completion_slack_derived          0.525926        0.618475                 0.173333                   0.112593
compute                           0.798148        0.139498                 0.071111                   0.045926
network                           0.891111        0.013913                 0.040000                   0.017778
queue                             0.551111        0.287235                 0.169630                   0.128148

Network shuffle preserves the argmax action 89.11%
of the time and produces KL=0.013913, far below
Queue/Batch corruption. Freezing Network to its mean has no significant paired performance effect,
whereas Queue removal severely degrades performance. Together these are strong diagnostic evidence
for `NETWORK_FEATURE_UNDERUSED=True`, not causal proof of why training produced it.

## 4. Stage E — Node/Center shortcut

The Actor has a shared node scorer and no explicit Node-ID or Center-ID input. Nevertheless, fixed
GPU/service profiles plus fixed Center network baselines make identity inferable. In real-support
network swap tests, only 33.31% of paired probability movements follow the exchanged
delay. In same-node temporal low/high comparisons controlling queue, Batch, slowdown and task type,
only 22.22% move in the correct direction. Replica 1 responds correctly, while
replicas 2/3 remain attached to the learned Node/Center preference.

The agreement of swap and within-node evidence supports
`NODE_CENTER_SHORTCUT_LEARNING=True`. It remains strong diagnostic evidence rather than a formal
causal intervention on training.

## 5. Stages F–H — gradients, optimizer and clipping

Frozen input-gradient sensitivity:

                          mean_scaled_dlogit  mean_scaled_dlogprob
feature                                                           
batch                               0.310522              0.275519
completion_slack_derived            0.601010              0.534200
compute                             0.211974              0.188462
network                             0.118032              0.104656
queue                               0.342363              0.306262

Policy-loss first-layer gradient contribution:

                          first_layer_feature_gradient_norm  first_layer_feature_gradient_mean_abs
feature                                                                                           
batch                                              0.062782                               0.000899
completion_slack_derived                           0.043557                               0.001333
compute                                            0.040891                               0.000915
network                                            0.029107                               0.000814
queue                                              0.024835                               0.000648

The learned frozen policy's standardized Network input sensitivity is lower
(19.59% of the strongest non-Network group), but the actual policy-loss
first-layer Network gradient is 61.10% of the strongest group. Therefore the
data do not support selective training-time Network gradient suppression:
`NETWORK_GRADIENT_SUPPRESSED=False`. The weaker frozen sensitivity is interpreted as an outcome of
the learned shortcut, not independently established as its cause.

Actor and Critic have separate neural parameters but share one Adam optimizer. PPO jointly clips
all parameters at 0.5. Median pre-clip Critic/Actor norm ratio is 1348.857, and median
common clip scale is 0.001648; thus Actor updates are massively reduced by Critic-dominated
joint clipping. `JOINT_GRADIENT_CLIPPING_SUPPRESSES_ACTOR=True` is confirmed for update magnitude,
but because Queue/Batch/Compute still learn, it is secondary rather than a Network-specific cause.

## 6. Stage I — conditional Advantage signal

         samples  matched_strata  high_minus_low_advantage  high_minus_low_return  high_minus_low_immediate_reward
feature                                                                                                           
network     9216              67                -16.771394             -25.236596                        -0.141559
queue       9216              94                 -0.468047              -2.881413                        -0.025957
batch       9216              89                 -3.092235              -3.002123                        -0.005220
compute     9216              84                 -3.159499              -5.919009                        -0.025051

The refined analysis fixes selected Node and task type and stratifies the other dynamic features.
High Network delay has mean Advantage difference -16.771394 across 67 matched strata,
so the existing rollout does contain a worse-outcome association. Consequently
`NETWORK_ADVANTAGE_SIGNAL_WEAK=False`. This conditional association is not counterfactual causal
attribution and cannot prove that PPO assigns the delayed cost to the correct action.

## 7. Optional frozen-policy ablation

                 row_type replica environment_seed       ablation  slo_goodput  violation_rate  p99_e2e  mean_queue_wait  mean_queue_depth  delta_slo_goodput_mean  delta_slo_goodput_ci95  delta_violation_rate_mean  delta_violation_rate_ci95  delta_p99_e2e_mean  delta_p99_e2e_ci95  delta_mean_queue_wait_mean  delta_mean_queue_wait_ci95  delta_mean_queue_depth_mean  delta_mean_queue_depth_ci95
aggregate_delta_vs_normal     ALL              ALL   network_mean          NaN             NaN      NaN              NaN               NaN                0.744444               12.196084                  -0.002862                   0.046916           -0.056450            0.200580                   -0.032331                    0.112803                    -0.918719                     2.649189
aggregate_delta_vs_normal     ALL              ALL     queue_mean          NaN             NaN      NaN              NaN               NaN              -62.722222               26.220302                   0.240142                   0.100346           29.484502           30.486300                   13.490291                   13.407174                    73.361194                    72.772435
aggregate_delta_vs_normal     ALL              ALL      batch_off          NaN             NaN      NaN              NaN               NaN               16.600000               28.757124                  -0.063649                   0.110060           -2.778014            2.827957                   -0.560968                    0.567877                   -12.233296                    12.382963
aggregate_delta_vs_normal     ALL              ALL compute_normal          NaN             NaN      NaN              NaN               NaN                8.305556               10.174296                  -0.031797                   0.038915            0.621620            1.251261                    0.008630                    0.168414                    -0.791018                     2.578319

These are paired inference-time ablations with unchanged weights. Network-mean effects have wide
CIs crossing zero; Queue-mean ablation causes large and consistent degradation. Batch/Compute
effects are policy- and interaction-dependent. No ablation retrained or modified PPO.

## 8. Root-cause ranking

PRIMARY_CAUSE = `NODE_CENTER_SHORTCUT_LEARNING`

SECONDARY_CAUSE = `SHARED_OPTIMIZER_OR_GRADIENT_CLIPPING`

Excluded: pipeline bug, unhealthy normalization scale, weak observed Advantage association, and
selective Network policy-gradient suppression. Supported: the policy relies on stable Node/Center
identity proxies instead of reliably following temporal delay; Critic-dominated joint clipping
severely limits all Actor update magnitudes and may make escaping that shortcut difficult.

## 9. Recommended next step and stop

Run one isolated **frozen center-identifiability/randomized-network-baseline diagnostic** before
changing optimizer or Reward. This directly tests whether removing the stable baseline-to-Center
association makes preferences follow delay, while keeping the trained weights frozen.

No Reward, normalization, observation, Actor/Critic architecture, optimizer, clipping, PPO
hyperparameter, workload, scenario, simulator or Local Controller was changed. No PPO was
retrained; no 280/300, formal test, MSL, network bonus, attention/GNN, or counterfactual mechanism
was run.
