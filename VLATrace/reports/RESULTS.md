# Reproducible synthetic evaluation

This report describes **5 deterministic scenarios in a 2D kinematic toy simulator with a handwritten controller**. It is not a benchmark of an actual VLA. The deliberate faults have known causes by construction.

| Scenario | Outcome | Steps | DTW distance to clean | First diagnostic |
|---|---|---:|---:|---|
| Nominal pick-and-place | success | 28 | 0.00000 | No flagged anomalies @ 0 |
| Repeat trial · slight noise | success | 29 | 0.00492 | No flagged anomalies @ 0 |
| Failure · stale perception | failure | 49 | 0.15727 | Observation / world mismatch @ 9 |
| Failure · actuator lag | failure | 49 | 0.03007 | Command / execution mismatch @ 20 |
| Recovery · refreshed perception | success | 28 | 0.04606 | No flagged anomalies @ 0 |

## Experimental interpretation

- **Stale perception:** the object shifts at step 9 while the observation remains outdated. The observation mismatch is flagged at step 9; a planned-versus-actual grasp mismatch appears at step 11. The task times out.
- **Observation refresh intervention:** the same object shift happens at step 9, but the simulated observation is refreshed and the queued chunk invalidated so the controller replans. The task completes in 28 steps.
- **Actuator under-delivery:** from step 20 onward, simulated actuation executes 29% of the commanded displacement. The command/execution signal flags this at step 20. The DTW heuristic alone does not flag sustained divergence at the current 0.085 threshold.
- **Repeat trial:** small deterministic motion noise still permits a successful task and yields a much smaller aligned distance than the stale-perception failure.

## Limitations

- These are deliberately scripted failure scenarios. Their detection on this dataset does not establish generalization.
- The original static world and future chunks are modelled through a 2D kinematic approximation, not visual perception or a dynamics engine.
- DTW alignment is descriptive; it cannot infer why a failure occurred. Its weighting and threshold are demo heuristics.
- The observation/world mismatch calculation can use simulation ground truth, which may be unavailable on physical robots.

## Reproduce

Run `python scripts/evaluate.py` and `python -m pytest -q` from the project root.
