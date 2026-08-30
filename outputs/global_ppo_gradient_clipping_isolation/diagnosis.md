# Actor / Critic Gradient Clipping Isolation Diagnosis

## Verdict

- `SEPARATE_CLIPPING_IMPLEMENTED_CORRECTLY = True`
- `JOINT_CLIPPING_SUPPRESSES_ACTOR = False`
- `SEPARATE_CLIPPING_INCREASES_ACTOR_UPDATE = False`
- `NETWORK_AWARENESS_IMPROVES = False`
- `NETWORK_AWARENESS_REPRODUCIBLE = False`
- `QUEUE_AWARENESS_RETAINED = True`
- `BATCH_AWARENESS_RETAINED = True`
- `COMPUTE_AWARENESS_RETAINED = True`
- `NO_NODE_COLLAPSE = True`
- `GLOBAL_PPO_MULTIDIMENSIONAL_STATE_USE = False`
- `SEPARATE_CLIPPING_FIX_SUCCESSFUL = False`
- `JOINT_CLIPPING_CAUSAL_FOR_NETWORK_INSTABILITY = False`
- `GLOBAL_PPO_COMPETITIVE_ON_COMBINED260 = False`
- `GLOBAL_PPO_BEATS_BATCH_AWARE_GREEDY_COMBINED260 = False`
- `SEPARATE_CLIPPING_DESTABILIZES_PPO = False`
- `NEXT_RECOMMENDED_DIRECTION = REVISIT_PPO_NETWORK_FEATURE_OPTIMIZATION`

## 1. Controlled implementation and actual update magnitude

Both variants use the same initialization, training traces, architecture, loss, update order and
single Adam optimizer. The only changed operation is the clipping parameter collection. The
implementation audit passed. Median Separate/Joint Actor relative-update ratio is
**0.933x**. Joint clipping strongly shrinks the raw Actor gradient, but this did not
shrink the realized Adam parameter step. Joint Actor median clip scale is
0.00262334; Separate is
1.

## 2. Network awareness and replica stability

At horizon 72, Joint mean in-distribution Delta P(high-low) is **0.015167**, Separate is
**0.020000**. Replica-level paired plus natural-trajectory Network-following counts are
Joint=1/3 and Separate=0/3. Full node/center/task confidence intervals are
in `network_sensitivity.csv`; stratified natural evidence is in `natural_network_response.csv`.

           variant  replica  paired_delta  paired_correct_fraction  natural_delta  natural_correct_fraction  network_following
joint_clip_current        1     -0.019397                 1.000000      -0.009499                  0.480000               True
joint_clip_current        2      0.027878                 0.000000       0.073515                  0.175676              False
joint_clip_current        3      0.037020                 0.000000       0.008769                  0.383562              False
     separate_clip        1     -0.016388                 0.722222       0.000051                  0.402778              False
     separate_clip        2      0.001245                 0.333333       0.023701                  0.462687              False
     separate_clip        3      0.075143                 0.000000       0.039710                  0.177215              False

## 3. Queue / Batch / Compute retention

           variant    test  mean_delta  correct_fraction
joint_clip_current   batch    0.272799          1.000000
joint_clip_current compute   -0.080854          1.000000
joint_clip_current network    0.015167          0.333333
joint_clip_current   queue   -0.063576          1.000000
     separate_clip   batch    0.123209          0.981481
     separate_clip compute   -0.012839          0.666667
     separate_clip network    0.020000          0.351852
     separate_clip   queue   -0.064973          1.000000

The multidimensional verdict requires correct horizon-72 Network, Queue, Batch and Compute response,
not performance alone.

## 4. Combined-260 development performance

            policy  runs  slo_goodput_mean  violation_rate_mean  p99_e2e_mean  mean_queue_wait_mean  mean_queue_depth_mean  max_queue_depth_mean  policy_entropy_mean  max_node_assignment_fraction_mean
    uniform_random     5        101.340000             0.611320      6.047181              1.558028              38.406952            163.800000        -1.000089e-12                           0.116706
   original_greedy     5        207.800000             0.202794      0.192846              0.043222               1.252387              7.800000        -1.000089e-12                           0.158477
batch_aware_greedy     5        219.420000             0.158141      0.175809              0.037709               1.092707              6.800000        -1.000089e-12                           0.158351
joint_clip_current    15        214.983333             0.175140      2.753773              0.538949              11.989313            136.333333         1.352093e+00                           0.242813
     separate_clip    15        227.600000             0.127023      3.085780              0.427565               6.328098            145.400000         1.460644e+00                           0.236852

Separate-minus-Joint paired deltas: goodput=12.616667,
violation=-0.048117, P99=0.332006s,
queue wait=-0.111385s, queue depth=-5.661215.
The complete 95% CIs are saved in the two paired CSVs. Competitiveness is strict: at least 90% of
BatchAwareGreedy goodput and no more than 1.25x its P99 and queue wait. Beating Greedy requires all
three of higher goodput, lower violation and lower P99.

## 5. Stability, collapse and causal conclusion

           variant  actor_relative_update_median  actor_update_median  critic_actor_preclip_ratio_median  actor_clip_scale_median  critic_clip_scale_median  approx_kl_abs_p95  clip_fraction_mean  entropy_final_mean  validation_return_h72_mean  validation_p99_h72_mean  nan_or_inf
joint_clip_current                      0.046896             0.486768                        1007.641639                 0.002623                  0.002623           0.010938            0.042088            1.305858                 -672.923796                 1.008903       False
     separate_clip                      0.043767             0.475715                         719.596422                 1.000000                  0.002431           0.011113            0.063114            1.450269                 -380.935613                 0.226625       False

Separate clipping is not accepted merely because Actor updates are larger: the success verdict also
requires reproducible Network response, retention of the other three state dimensions, no node over
80%, improved tail metrics and no KL/NaN instability. On these predeclared conditions,
`JOINT_CLIPPING_CAUSAL_FOR_NETWORK_INSTABILITY=False`.

Only Combined-260 was used. No optimizer split, LR/entropy/reward/state/normalization/network/
workload/Actor/Critic/Local-controller change, 280/300/320, formal test or MSL was performed. The
experiment stops here with the single next direction shown above.
