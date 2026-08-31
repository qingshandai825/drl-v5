# Global PPO Network Delayed Credit Diagnosis

## Final verdict

- `NETWORK_MONOTONICITY_ASSUMPTION_VALID = False`
- `NETWORK_EFFECT_VISIBLE_IN_IMMEDIATE_INTERVAL = False`
- `NETWORK_EFFECT_DELAYED_BEYOND_NEXT_DECISION = True`
- `GAE_TIME_ATTENUATION_SEVERE = False`
- `INTERVENING_ACTION_COUNT_HIGH = True`
- `INTERVENING_ACTION_CREDIT_CONTAMINATION_SUPPORTED = True`
- `ROLLOUT_BOUNDARY_CENSORING_MATERIAL = True`
- `NETWORK_LAGGED_REWARD_SIGNAL_PRESENT = True`
- `COMPUTE_CREDIT_CLEANER_THAN_NETWORK = True`
- `NETWORK_DELAYED_CREDIT_SUPPORTED = True`
- `MONOTONIC_NETWORK_PROBE_STILL_VALID = False`
- `ROOT_CAUSE_IDENTIFIED = True`
- `PRIMARY_ROOT_CAUSE = NETWORK_MONOTONICITY_CRITERION_INVALID`
- `SECONDARY_ROOT_CAUSE = INTERVENING_ACTION_CREDIT_CONTAMINATION`
- `ROOT_CAUSE_CONFIDENCE = HIGH`
- `NEXT_RECOMMENDED_DIRECTION = REDEFINE_NETWORK_AWARENESS_FOR_BATCH_SYSTEM`

## 1. Physical and decision-index timing

Median interarrival time was 0.002636s and median Network transit was 0.015000s. Median routing decisions before Node arrival, compute start, and finish were 3.0, 10.0, and 20.0.

## 2. Immediate reward visibility

Before the next decision, Node arrival occurred for 11.59%, compute start for 1.48%, finish for 0.00%, and deadline evaluation for 0.00%. Only 0.0039% could expose a completion-dependent holding consequence. Global holding cost exists immediately, but that is not the current action's marginal Network consequence.

## 3. CT-GAE and Advantage timing

The exact frozen CT-GAE kernel weight is 0.994757 at 5ms, 0.984354 at 15ms, 0.968953 at 30ms, 0.948793 at 50ms, 0.900208 at 100ms, and 0.827594 at 180ms. Time attenuation is therefore not severe. Explicit TD-error decomposition reconstructed every Advantage with maximum absolute error 0.000007627; 90.27% of Network-only absolute contribution mass lay after the selected task finished. This describes temporal composition, not task-specific causality.

## 4. Intervening actions and boundary censoring

Median intervening actions before Network-only task finish were 18.0; many unrelated actions therefore share the later reward/TD-error stream. For the final 10/20/50 actions, finish-after-boundary fractions were 94.58%, 70.62%, and 31.42%. Boundary censoring is material near the cutoff, but V(s_T) bootstrap remains active and it is not ranked as the primary cause.

## 5. Lagged Network signal and Compute control

Matched Network strata had no CI-separated reward difference at 5ms or 10ms. The first stable negative HIGH-minus-LOW reward appeared at 20ms: -0.055477, 95% CI [-0.109546, -0.004822]. Compute slowdown produced a stable signal at 5ms: -0.220468, 95% CI [-0.335902, -0.118930]. Compute credit is cleaner because its conditional reward separation is earlier and much stronger, not because fewer decisions occur before finish.

## 6. Paired Network-delay monotonicity audit

All 150 LOW/HIGH pairs retained identical sampling-generator streams (100.00%). LOW delay improved frozen objective J in 29.33%, HIGH delay improved it in 29.33%, and 41.33% tied. Mean HIGH-LOW J was -0.032806, bootstrap 95% CI [-0.572348, 0.683035]. Among HIGH-better cases, 75.00% changed downstream Batch4 count. Strict state-independent monotonic Network harm is therefore invalid in this Batch/Queue/SafeReorder system.

Physical delay, decision-index delay, GAE attenuation, and intervening-action contamination are distinct. The data support delayed and contaminated credit, but the invalid monotonic criterion ranks first because the previous probe labels a substantial set of genuinely beneficial HIGH-delay branches as wrong.

## 7. Network-only high-performance mechanism

| policy | replica | seed | slo_goodput | violation_rate | p99_e2e | mean_queue_wait | mean_queue_depth | batch4_task_ratio | mean_utilization | a100_assignment_ratio | t4_assignment_ratio | mean_experienced_network_delay | mean_same_type_post_dispatch | mean_in_flight_count_at_decision | assignment_N1 | assignment_N2 | assignment_N3 | assignment_N4 | assignment_N5 | assignment_N6 | assignment_N7 | assignment_N8 | assignment_N9 | center_C1_assignment | center_C2_assignment | center_C3_assignment | task_resnet_a100_ratio | task_bert_a100_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| batch_aware_greedy_safe_reorder | nan | 80003.000000 | 245.830000 | 0.056999 | 0.137789 | 0.030334 | 0.878382 | 0.048393 | 0.893680 | 0.575024 | 0.424976 | 0.017205 | 0.000000 | nan | 0.152905 | 0.152383 | 0.099648 | 0.144281 | 0.095593 | 0.094705 | 0.125454 | 0.068209 | 0.066821 | 0.404937 | 0.334579 | 0.260484 | 0.374733 | 0.871430 |
| ppo | 2.000000 | 80003.000000 | 257.993333 | 0.010217 | 0.146629 | 0.020332 | 0.588882 | 0.241986 | 0.800810 | 0.761472 | 0.238528 | 0.015807 | 2.179480 | 2.007182 | 0.221350 | 0.223400 | 0.048072 | 0.183730 | 0.048186 | 0.048197 | 0.132992 | 0.046724 | 0.047349 | 0.492822 | 0.280113 | 0.227065 | 0.958214 | 0.470111 |

PPO improved goodput/violation while using more Batch4 (24.20% vs 4.84%), lower queue depth (0.589 vs 0.878), and more A100 routing (76.15% vs 57.50%). Experienced Network delay was only modestly lower (0.015807s vs 0.017205s). The aggregate gain is therefore mainly associated with placement/Queue/Batch/GPU-use structure, with possible non-monotonic timing interactions, rather than a reproducible monotonic Network response.

## 8. Scope

No PPO weights were updated and no Reward, CT-GAE, observation, normalization, Actor/Critic, optimizer, simulator, Batch, SafeReorder, workload, topology or SLO definition was modified. No next-stage mechanism was implemented.
