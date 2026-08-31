# Advantage Normalization Isolation Ablation

## Verdict

- `ADVANTAGE_MODE_IMPLEMENTATION_CORRECT = True`
- `SINGLE_UPDATE_SCALE_ONLY_IMPROVES_CREDIT_ALIGNMENT = False`
- `SINGLE_UPDATE_SCALE_ONLY_IMPROVES_GRADIENT_ALIGNMENT = False`
- `SINGLE_UPDATE_SCALE_ONLY_STABLE = True`
- `MEAN_CENTERING_MECHANISM_SUSPECTED = False`
- `FULL_TRAINING_RUN = False`
- `SCALE_ONLY_JOINT_ALIGNMENT_IMPROVED = NotRun`
- `SCALE_ONLY_REGRET_IMPROVED = NotRun`
- `SCALE_ONLY_REPLICA_STABILITY_IMPROVED = NotRun`
- `SCALE_ONLY_COMBINED260_COMPETITIVE = NotRun`
- `ADVANTAGE_CENTERING_CONTRIBUTING_FACTOR = False`
- `ADVANTAGE_CENTERING_PRIMARY_ROOT_CAUSE = False`
- `CREDIT_TO_UPDATE_ALIGNMENT_REPAIRED = False`
- `ROOT_CAUSE_CONFIDENCE = MEDIUM`
- `NEXT_RECOMMENDED_DIRECTION = REJECT_ADVANTAGE_CENTERING_HYPOTHESIS`
- `paired_credit_accuracy_improvement = 0.0533333333333333`
- `paired_credit_improvement_ci95_low = -0.0533333333333333`
- `paired_credit_improvement_ci95_high = 0.16`
- `paired_gradient_accuracy_improvement = -0.0111111111111111`
- `paired_gradient_improvement_ci95_low = -0.1444444444444444`
- `paired_gradient_improvement_ci95_high = 0.1222222222222222`

## Stage A paired evidence

CURRENT credit accuracy=0.4133; SCALE_ONLY=0.4667. Sign-flip rates are 0.4400 and 0.0000, respectively.

CURRENT gradient accuracy=0.4667; SCALE_ONLY=0.4556. The paired improvement CI includes zero, so removal of centering did not reliably improve oracle-aligned gradients.

Nine paired pre-update cases were evaluated (3 replicas x checkpoints 24/48/72). All updates were finite. Maximum absolute KL=0.017519; maximum actor relative update=0.080074.

After one full update, CURRENT versus SCALE_ONLY aggregate fixed-oracle pairwise concordance was 0.504110 versus 0.504764; normalized regret was 0.515285 versus 0.514818. SCALE_ONLY improved pairwise in 5/9 cases and regret in 6/9, with mean changes only 0.000653 and 0.000467. This is not a consistent, material single-update alignment gain.

Combined-260 development means were auxiliary only: CURRENT/SCALE_ONLY goodput=196.339/203.028, violation=0.2430/0.2167, and P99=0.8204/0.6775s. One update is not interpreted as final policy performance.

## Interpretation

SCALE_ONLY deterministically removes the centering-induced sign flips, but in these paired states the flips include both corrections and errors. Preserving the raw GAE sign therefore did not produce a statistically reliable gain in oracle-aligned credit or actual Actor-gradient direction.

RAW is secondary only because it changes effective gradient scale. No conclusion that unnormalized advantages are preferable is drawn from RAW.

Historical checkpoints did not persist Adam optimizer moments. Stage A therefore used a fresh optimizer state copied identically across all three arms for each pre-update checkpoint. This preserves the causal arm comparison but limits root-cause confidence to MEDIUM.

Stage B was not run because the preregistered Stage A mechanism gate failed. No Reward/SLO/GAE/model/observation/optimizer hyperparameter/simulator/curriculum change, P99 repair, formal benchmark or MSL was performed.
