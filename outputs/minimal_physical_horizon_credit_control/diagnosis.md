# Minimal Physical-Horizon Credit Control

## Stage A — Frozen Credit Alignment Gate

- `PHYSICAL_HORIZON_IMPLEMENTATION_CORRECT = True`
- `STATE_MATCH_EXACT = True`
- `STAGE_A_GATE_PASS = False`
- `SELECTED_CREDIT_MODE = NONE`
- `SELECTED_RAW_CREDIT_SIGN_ACCURACY = NotSelected`
- `SELECTED_NORMALIZED_CREDIT_SIGN_ACCURACY = NotSelected`
- `SELECTED_PAIRWISE_CONCORDANCE = NotSelected`
- `SELECTED_SPEARMAN_RHO = NotSelected`
- `SELECTED_FALSE_REINFORCEMENT_RATE = NotSelected`
- `STAGE_B_RUN = False`
- `TRAINING_STABLE = NotRun`
- `TREATMENT_POLICY_PAIRWISE_BETTER = NotRun`
- `TREATMENT_POLICY_RANK_BETTER = NotRun`
- `TREATMENT_POLICY_REGRET_BETTER = NotRun`
- `REPLICA_STABILITY_IMPROVED = NotRun`
- `COMBINED_GOODPUT_NON_DEGRADED = NotRun`
- `COMBINED_VIOLATION_NON_DEGRADED = NotRun`
- `CATASTROPHIC_TAIL_PRESENT = NotRun`
- `CREDIT_FIX_SUCCESSFUL = False`
- `FINAL_CLASSIFICATION = PHYSICAL_HORIZON_CREDIT_NOT_SUFFICIENT`
- `ROOT_CAUSE_CONFIDENCE = HIGH`
- `NEXT_RECOMMENDED_DIRECTION = DESIGN_ALTERNATIVE_MINIMAL_ACTION_ALIGNED_CREDIT`
- `MAX_IMPLEMENTATION_ABSOLUTE_ERROR = 7.105427357601002e-15`
- `MAX_FORMULA_RECONSTRUCTION_ERROR = 1.4210854715202004e-14`
- `MAX_CENSORED_DIAGNOSTIC_DIVERGENCE = 18.7690552313424`

| Credit mode | Normalized sign | Pairwise | Spearman | False reinforcement | Boundary censored |
|---|---:|---:|---:|---:|---:|
| CURRENT_CT_GAE | 0.4133 | 0.4498 | -0.1428 | 0.3733 | 0.0000 |
| PHYSICAL_HORIZON_50MS | 0.4867 | 0.4553 | -0.1113 | 0.3400 | 0.0067 |
| PHYSICAL_HORIZON_100MS | 0.4400 | 0.4553 | -0.1217 | 0.3800 | 0.0067 |
| PHYSICAL_HORIZON_180MS | 0.4467 | 0.4719 | -0.0849 | 0.3733 | 0.0200 |

## Gate details

```text
           credit_mode  sign_accuracy_gt_055  pairwise_gt_current_plus_005  pairwise_difference_ci_positive  spearman_gt_current  false_reinforcement_below_current  replicas_consistent_at_least_2  boundary_not_primary_explanation  implementation_correct  replicas_directionally_improved  complete_subset_pairwise  STAGE_A_GATE_PASS SELECTED_CREDIT_MODE
 PHYSICAL_HORIZON_50MS                 False                         False                            False                 True                               True                            True                             False                    True                                2                  0.454018              False                 NONE
PHYSICAL_HORIZON_100MS                 False                         False                            False                 True                              False                            True                             False                    True                                2                  0.452476              False                 NONE
PHYSICAL_HORIZON_180MS                 False                         False                            False                 True                              False                            True                             False                    True                                3                  0.471997              False                 NONE
```

Stage B and Stage C were not run in this invocation. The experiment specification forbids automatically crossing the Stage A gate; the generated Stage B/C CSV files therefore contain an explicit `NotRun` manifest.

## Relation to Final Joint Scheduling Benchmark

This gate tests only whether a finite physical-time credit target better represents the joint Network + Compute + Queue + Batch + SLO node value. It does not redefine the project as Physical-Horizon PPO or as an open-ended GAE study. No Reward, SLO, observation, Actor/Critic architecture, simulator, Batch, workload, topology, optimizer or policy-loss semantics were changed.
