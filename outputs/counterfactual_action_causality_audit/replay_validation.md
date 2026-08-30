# Counterfactual Replay Validation

`COUNTERFACTUAL_REPLAY_VALIDATED=True`

| Test | PASS | Detail |
| --- | --- | --- |
| same_snapshot_same_action | True | full task/result fingerprint equality |
| actual_action_matches_original | True | original episode vs restored actual-action branch |
| branch_isolation | True | immutable snapshot digest unchanged after two branches |
| common_random_numbers | True | exogenous_digest=38cbb84880d98729ca1dcdb39bc99b976a5e0a92a28cbcbc95f169e0f86e9af3 |
| canonical_duplicate_elimination | True | execution_signatures=[('T0000233',), ('T0000233', 'T0000234', 'T0000243', 'T0000249')] |
