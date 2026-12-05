# Learned policy evaluation report

**Environment:** custom 2D tabletop manipulation simulation with rendered 40×40 RGB images, two movable colored blocks, two target bins, idealized proximity grasps and a deterministic XY servo. Not MuJoCo/LIBERO.

**Policy:** supervised, tiny CNN spatial selector conditioned on an instruction token and gripper holding state. It predicts a target waypoint; script-controlled servo and grasp convert the waypoint into action chunks. Not a pretrained general-purpose VLA and not end-to-end learned motor control.

**Training:** 450 randomly generated scenes × 4 color targets = 1,800 labeled images/target pairs; 6 epochs; no external dataset; seed 4. Success criteria: release requested block in requested bin within 62 control steps. Evaluated on 32 fresh deterministic scene seeds per condition, four source/destination combinations.

| Perturbation | Successes / 32 | Success rate | Wilson 95% CI |
|---|---:|---:|---:|
| Nominal | 32/32 | 100% | 89%–100% |
| Object moved / fresh image | 32/32 | 100% | 89%–100% |
| Frozen camera | 14/32 | 44% | 28%–61% |
| Wrong instruction | 8/32 | 25% | 13%–42% |
| No visual input | 0/32 | 0% | 0%–11% |
| Actuator lag | 32/32 | 100% | 89%–100% |

**Interpretation:** Removing the camera or substituting the language instruction reduces task performance, showing the trained waypoint model uses the visual and task modalities. Frozen camera input following an object displacement causes failures despite successful fresh-camera runs. All rates are illustrative, depend on easy task design and idealized low-level control, and cannot be compared to LIBERO or real-robot results.
