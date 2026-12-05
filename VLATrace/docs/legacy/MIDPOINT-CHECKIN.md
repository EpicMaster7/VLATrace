# VCG Midpoint Check-In: Rollout Lab

## 20-second opening

My capstone is a VLA evaluation and debugging platform. The specific problem I'm targeting is that robot-policy behavior is hard to debug when we only see whether a task succeeded. We want to inspect what the policy believed, what action chunk it planned, what actually executed, and where a failed rollout first differed from a successful one.

## 75-second demo

1. **Show the live interactive viewer:** point out recorded steps, action chunks, and baseline run.
2. **Failure A, stale perception:** seek to step 9. The simulated block moves but the observation marker stays in the old location. At step 11 the planned holding state no longer matches real state. The command/execution gap stays near zero, so the failure is not explained by motor lag.
3. **Failure B, actuator under-delivery:** switch episodes and jump to step 20. Predicted commands are not fully executed. The action gap plot changes while the perception gap is zero.
4. **Comparison:** both runs are aligned to a successful baseline using DTW, so differing rollout lengths do not make frame indices directly comparable.

## What has been implemented

- A small deterministic 2D kinematic manipulation simulator with a handwritten action-chunk controller.
- Four local episode datasets: two completed tasks, one stale-perception failure, one actuator-lag failure.
- Step-synchronized records for observed state, true state, predicted actions, executed actions, and task events.
- A working browser app with playback, action-chunk inspection, diagnostics, DTW comparison, import/export, and a REST API.
- Automated tests for expected scenarios, reproducibility, DTW and API endpoints.

## Caveat to say up front

This proof of concept **does not yet run SmolVLA or a real 3D physics simulator**. The controller is deliberately synthetic. The purpose of this first milestone was to verify the debugging architecture, error signals and comparison workflow before investing time in pretrained-model setup.

## Key engineering choices

- **Offline first:** no dependence on external robot operators or GPU for the MVP.
- **Keep observation and ground truth separate:** otherwise perception failures are invisible.
- **Store the entire action chunk:** the executed action alone cannot show what the policy thought would happen over the next few steps.
- **Use DTW for comparison:** rollouts can have different lengths and pacing; absolute frame indices are misleading.
- **No time-series DB yet:** small JSON episodes are sufficient at prototype scale and make iteration fast.

## Next 2 weeks

1. Try a LeRobot + LIBERO environment with a pretrained policy (check hardware/compute first).
2. Capture at least one *real model inference* rollout in the same normalized schema.
3. Integrate actual images/video into the timeline.
4. Add 5-10 repeated policy evaluations across changes in object position and record success/failure.

## Likely questions and clear responses

**Q: Why not use Rerun or Foxglove?**  
Those are capable general-purpose viewers. My goal is the VLA-specific comparison layer: link language, chunked policy intent, executed actions, actual states, success/failure, and cross-episode divergence. The current prototype is a first step toward that distinction, not a replacement for their full feature sets.

**Q: Isn't this a dashboard?**  
The viewer is one component. The recorded data contract, controlled fault scenarios, difference signals, alignment algorithm, import/export and API form the implemented software work. I can demonstrate a perception fault and a motor fault triggering different diagnostics.

**Q: What is actual VLA integration?**  
It remains the next milestone. The existing environment is synthetic, and claiming it is a VLA would be inaccurate. I have the logging schema and analysis interface ready to accept policy-generated actions.

**Q: What is the biggest blocker?**  
Getting a pretrained VLA running in a compatible manipulation simulator with accessible inference hooks and sufficient compute. That is the next research/implementation dependency.

**Q: How do you know the divergence is correct?**  
The current DTW score and threshold are heuristics tested on known synthetic fault injections. It needs benchmarking across genuine robot policies and failure labels before making general accuracy claims.
