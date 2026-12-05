# RolloutLab: Real SmolVLA success–failure comparison

## Evidence and provenance

This package uses recordings uploaded by the user from the genuine `HuggingFaceVLA/smolvla_libero` checkpoint evaluated in LIBERO Object, task 0. The instruction in all four episodes was: **“pick up the alphabet soup and place it in the basket.”** The original episode (seed 1000) is from the user's earlier `rolloutlab_real_smolvla.zip` and the three follow-up episodes (seeds 1001–1003) are from the current `rolloutlab_followup.zip`. The JSON camera frames were taken from `rolloutlab_portable_traces.zip` and checked against outcomes from the raw follow-up evaluation logs.

| Seed | Result (LIBERO) | Frames | Recorded duration | Terminal reward |
|---:|---|---:|---:|---:|
| 1000 | Success | 165 | 8.20 seconds | 1.0 |
| 1001 | Success | 175 | 8.70 seconds | 1.0 |
| 1002 | Success | 189 | 9.40 seconds | 1.0 |
| 1003 | **Failure** | 280 | 13.95 seconds | 0.0 |

Four observations are **not** a model benchmark. The observed success fraction here is 3/4; it should not be advertised as an estimate of SmolVLA's typical task success rate. Neither the checkpoint nor the general task is changed between these four runs. We have not established which internal policy mechanism explains the differing result.

## What the camera recordings reveal

The 1001 and 1002 success recordings visibly end with the gripper over the basket. The 1003 failure does **not** make the corresponding movement toward the basket; instead, the gripper spends much of the later episode toward the right-hand objects on the table. This suggests the interaction/trajectory is different, but the source data do **not** contain object detection annotations, predicted multi-step chunks, or a causal error label. It would be premature to call this 'wrong-object grasp' or a particular perception failure.

All four episodes begin with the same 8D recorded state vector. At **equal timesteps**, comparing seed 1001 with seed 1003, the Euclidean difference in state channels 0–2 exceeds an arbitrary diagnostic threshold of 0.10 at frame 74, or approximately **3.70 seconds**. In contrast, seed 1002 versus seed 1001 stays below that threshold over their shared 175 frames. This threshold is chosen to make a visual comparison easy and **is not a calibrated fault detector**. The trajectory differences are observational; state channel semantics and physical units have not been independently calibrated here.

## How to demo

1. Download and open `RolloutLab_Real_Failure_Comparison.html` in Chrome. It is fully self-contained and does not require Colab, Python, or network access.
2. Confirm **Reference: SUCCESS · seed 1001** and **Comparison: FAILURE · seed 1003**.
3. Start with **Same timestep** alignment and click **Jump to 0.10 separation**. This locates approximately 3.7 seconds in both runs.
4. Scrub toward 5–8 seconds. Compare both camera perspectives and watch the chart lines diverge. Extend toward the end of the failure run by switching the *reference* to the failure (or simply watch its final frames in the contact sheet).
5. Select **DTW (trajectory)** to demonstrate how runs can be compared after aligning by state shape instead of wall-clock time. Note that DTW may hide some timing-related differences, so both methods should be inspected.
6. Switch comparison from failure seed 1003 to success seed 1002. The differing trajectory patterns provide a useful contrast.

## What is implemented

- Browser replay of real SmolVLA camera frames from two viewpoints and synchronized state/action vectors.
- Comparing four verified same-task recorded episodes, including a real failed run.
- Same-timestep and dynamic-time-warping (DTW) alignment based on state channels 0–2.
- State/action waveform charting with selectable channels.
- A simple, configurable-by-source-code raw state separation inspection point (0.10) for demonstrating divergence.
- Experimental provenance, task/outcome labels, and non-causal diagnostics.

## What is *not* implemented or established

- Capturing **unexecuted future action chunks** from inside SmolVLA inference. Only actions actually selected/recorded are available.
- Distinguishing the model's desired physical movement from **measured** motor execution error (these are not independent sensors).
- Validated object tracking, language grounding error annotation, or a definitive reason for seed 1003's failure.
- Model fine-tuning, policy recovery or real-world hardware deployment.

## Strongest next experiment

Instrument LeRobot policy inference (ideally at the action-chunk output boundary) to log the complete predicted future action sequence, timestamp and observation identity for every inference call, as separate metadata alongside the standard episode recording. With those logs, compare how plans evolve (or go stale) in the successful vs failed run. Also record additional task-0 episodes to confirm whether the observed failure mode repeats before making general claims.
