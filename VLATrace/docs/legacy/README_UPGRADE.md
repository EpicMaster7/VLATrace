# RolloutLab v0.3 — Learned visual-policy experiments

This extends the original scripted/recorded RolloutLab midpoint demo with **a trained visual and instruction-conditioned waypoint policy**, a small rendered 2D tabletop simulator, reproducible ablation experiments, and learned-policy episodes compatible with the existing debugger.

## What is genuinely implemented

- Generates 40×40 RGB tabletop observations with two blocks (red/blue), two bins (green/yellow), a gripper and randomized layouts.
- Trains a small neural visual grounding module (**1,393 trainable parameters**) from simulator-derived object masks, conditioned on a task-color token and grasping stage.
- Predicts a continuous XY target waypoint from the image+task. A deterministic servo/gripper primitive expands that waypoint into an action chunk and executes it.
- Logs each predicted chunk, rendered RGB input, true world state, applied XY motion and outcome using RolloutLab's existing episode schema.
- Tests normal conditions, displacement with refreshed/frozen camera, wrong language instruction, missing camera input, and actuator lag.
- Exposes both the original scripted midpoint episodes and the new learned-policy episodes in the same browser viewer, including camera preview, learned waypoint overlay, DTW and diagnostics.

## What is *not* implemented

This is **not** a pretrained foundation VLA (SmolVLA/OpenVLA/etc.), not physics-based MuJoCo/LIBERO, not a real robot, not general natural-language understanding, and not learned low-level motor/gripper control. Training is supervised visual grounding rather than imitation learning from actual robot demonstrations. The benchmark numbers are only for this simplified self-generated environment.

## Open the no-install demo

Download `RolloutLab_LearnedVLA_Demo.html` and open it in Chrome. The generated episodes are embedded into the file, so no server or network is required. It defaults to the learned-policy frozen-camera failure. Select the adjacent success run to compare.

## Reproduce the experiments

Use Python 3.10+ with a supported PyTorch version; the included model was trained/tested with CPU PyTorch. From this folder:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-ml.txt

# Train the small learned visual selector (updates the checkpoint).
python -m learned_vla.train --scenes 450 --epochs 6 --out models/tiny_vla.pt

# Six conditions × 32 seeds; prints measured success rates.
python -m learned_vla.rollout --model models/tiny_vla.pt --seeds 32 --out experiments/eval_32.json

# Produce report, figures and dataset episodes.
python scripts/generate_learned_episodes.py
python scripts/create_vla_report.py
python scripts/extra_figures.py
python scripts/build_offline.py

# Run tests.
python -m pytest -q

# Optional: use the FastAPI server rather than the offline HTML.
python -m uvicorn app.server:app --reload
```

The exact included trained checkpoint and evaluation outputs are already included. Re-running training can produce slightly different results across platforms/PyTorch builds.

## Important project files

```text
learned_vla/scene.py      2D tabletop simulator and RGB renderer
learned_vla/model.py      TinyVLAPolicy CNN+task spatial selector
learned_vla/train.py      Generated supervision and training
learned_vla/rollout.py    Reproducible runs and ablations
models/tiny_vla.pt        Trained neural weights (not a SmolVLA checkpoint)
experiments/eval_32.json  192 individual evaluation outcomes
experiments/summary.csv   Aggregated results with Wilson intervals
data/vla_*.json           Selected recorded learned-policy episodes
app/                      Previous RolloutLab API/schema/diagnostics
static/                   Existing RolloutLab frontend, now upgraded for RGB
scripts/build_offline.py  Bundle standalone HTML demo
scripts/import_real_trace.py   Strict adapter for externally recorded 7D/8D trace
```

## Connect to a real pretrained VLA

Read [`docs/REAL_VLA_RUNBOOK.md`](docs/REAL_VLA_RUNBOOK.md). The official LeRobot LIBERO simulation benchmark currently requires **Linux**, and running a pretrained VLA realistically benefits from an NVIDIA GPU. A verified official example uses the `lerobot/smolvla_libero` checkpoint. That execution and integration are future work: they were **not run** in this CPU-only, network-isolated environment.

## Methodology and measured outcomes

See [`experiments/REPORT.md`](experiments/REPORT.md), plots, and raw `eval_32.json`. Each condition uses 32 deterministically seeded episodes. A task succeeds only when the requested block is delivered to the requested bin before the 62-step cutoff. Do not extrapolate toy-simulation rates to physical robotics.
