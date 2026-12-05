# Connecting the upgraded RolloutLab to a real pretrained VLA

## Honest status

The included runnable experiment trains a **small, supervised RGB+instruction-conditioned waypoint selector** in a **custom 2D tabletop simulator**. It uses a scripted movement/grasp primitive. That is a meaningful learned-policy step beyond the original midpoint's fully scripted controller, but it is **not pretrained SmolVLA**, **not learned continuous gripper control**, and **not MuJoCo/LIBERO physics**.

### Next milestone: run actual SmolVLA on LIBERO

As of December 2026, Hugging Face's official LeRobot documentation provides a LIBERO benchmark integrated with `lerobot-eval`, including published SmolVLA policy checkpoints. The benchmark currently requires **Linux**, plus its simulator and policy dependencies. On a Mac, use a **Linux GPU VM / Colab / cloud Linux GPU**, not native macOS for LIBERO.

Sources:
- Official LIBERO guide: https://huggingface.co/docs/lerobot/libero
- Official local/served simulator guide, including tested command flags: https://huggingface.co/docs/lerobot/simulation
- Official LeRobot install: https://huggingface.co/docs/lerobot/installation
- SmolVLA checkpoint: https://huggingface.co/lerobot/smolvla_libero

#### Step A. Linux GPU prerequisites

1. Provision a Linux machine with an NVIDIA GPU and internet, then check `nvidia-smi`.
2. Create a fresh Python environment, install PyTorch compatible with the GPU, and install LeRobot with the `libero` and `smolvla` extras following the official installation guide.
3. Export `MUJOCO_GL=egl` for headless MuJoCo rendering.
4. Confirm `python -c 'import torch; print(torch.cuda.is_available())'` prints `True` before beginning evaluation.

Example setup (not executed in this CPU-only sandbox):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
# Consult https://huggingface.co/docs/lerobot/installation for the current PyTorch install.
git clone https://github.com/huggingface/lerobot.git
cd lerobot
pip install -e '.[libero,smolvla]'
export MUJOCO_GL=egl
```

#### Step B. One genuine LIBERO SmolVLA episode

This is based on the currently documented command under [Simulation: Local or Served](https://huggingface.co/docs/lerobot/simulation):

```bash
lerobot-eval \
  --policy.path=lerobot/smolvla_libero \
  --policy.pretrained_revision=a24f1f380461b665158d52acd140152c79e8b36d \
  --policy.device=cuda \
  --env.type=libero \
  --env.task=libero_spatial \
  --env.task_ids='[0]' \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --eval.n_episodes=1 \
  --eval.batch_size=1 \
  --output_dir=outputs/eval_libero
```

**Do not claim this has run until the actual command finishes and its outputs have been inspected.** If the checkpoint or CLI changes, follow the linked official guide and pin compatible versions.

#### Step C. Capturing genuine predicted vs executed actions

`lerobot-eval` produces benchmark metrics, but those metrics alone may not include full per-step data or internal predicted action chunks. For RolloutLab, instrument the inference loop to collect:

- Timestamp and task instruction
- RGB observation at policy inference time, including camera names
- Full proprioceptive state (LIBERO typically 8D)
- Full policy output action (LIBERO typically 7D continuous action)
- Actual next simulator state, so applied motion can be measured rather than guessed
- Chunk issuance time and all predicted actions, not merely the one action popped from a queue
- Episode outcome from the environment evaluator

Store the above as a trace; `scripts/import_real_trace.py` includes a strict, tested adapter for a simple export format (first two EEF/action dimensions visualized; full 7D/8D arrays retained as metadata). **Export each frame with `commanded_eef_delta_xy` already transformed to Cartesian state units, along with `object_xy` and `target_xy`; otherwise the adapter refuses the trace rather than fabricating a comparison.** The adapter is ready, but it is not connected to the LeRobot evaluation loop yet.** That integration remains real work.

#### Step D. Scientific comparison

Once live benchmark traces are recorded, rerun the same fixed task/seed under at least two execution settings, e.g. action chunk length, refresh cadence, or controlled perception perturbation. Compare success rates and plot where commanded actions and measured simulator state begin to disagree. Do not ascribe causes from DTW alone.

## What makes a compelling final demo

1. Two runs of one LIBERO task with the same language command and seed.
2. A visible failure in camera frames and robot state.
3. Full predicted chunk versus executed 7D action/state trend.
4. A diagnostic hypothesis and controlled follow-up.

Until Step B and C are complete, the project should be introduced as a **trained tiny visual-language policy and debugging testbed**, with pretrained VLA + realistic physics as planned integration.
