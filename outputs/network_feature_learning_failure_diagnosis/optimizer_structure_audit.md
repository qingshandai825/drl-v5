# Optimizer Structure Audit

- Actor parameters: `node_encoder + node_scorer`; Critic parameters: separate `critic` MLP. No shared neural parameters.
- Optimizer: one Adam instance over `model.parameters()`, so Actor and Critic share optimizer step/configuration but not moments for the same parameter.
- Total loss: `policy_loss + 0.5 * value_loss - 0.0025 * entropy`.
- Clipping target: Actor and Critic parameters jointly through `clip_grad_norm_(model.parameters(), 0.5)`.
- Median pre-clip critic/actor norm ratio: `1348.857243`.
- Median common clipping scale: `0.001648`. The same multiplicative scale applies to both branches.

This is an implementation audit plus measured diagnostic evidence; it is not by itself causal proof that joint clipping caused the learned policy.
