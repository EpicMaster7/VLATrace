# RolloutLab | Real pretrained-VLA bridge

## Goal

Evaluate an **actual pretrained SmolVLA** policy in the **LIBERO** robot-physics benchmark, save its **native LeRobotDataset recordings**, and inspect them in a RolloutLab browser tool that understands full 8D state, 7D actions, camera streams and task instructions.

This is the next milestone following the custom tiny trained RGB+task waypoint policy.

## Status (Dec 2026)

**Tested here:** Python exporter against a LeRobot-shaped dataset fixture (5 new tests), existing RolloutLab regression tests (20 overall), standalone inspector under a headless Chromium page using embedded *fixture* data, JavaScript syntax. The viewer supports two camera streams, full state/action vector scrub, per-channel charting, and state-based DTW across two recordings.

**Not run here:** actual SmolVLA inference, LIBERO simulation, official dataset recording, or export of actual LeRobotDataset. This sandbox is CPU-only and blocks internet downloads. The inspector fixture is explicitly generated and not evidence of VLA performance.

## 1) Run SmolVLA + LIBERO on Linux GPU

On **Linux** with a working NVIDIA GPU and internet access, in a fresh environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
git clone https://github.com/huggingface/lerobot.git
cd lerobot
python -m pip install -e '.[libero,smolvla]'
python -c 'import torch; print("CUDA available:", torch.cuda.is_available())'
export MUJOCO_GL=egl
```

**Read current requirements before installing:**
- https://huggingface.co/docs/lerobot/installation
- https://huggingface.co/docs/lerobot/libero

Then run a single suite/task with recording enabled:

```bash
lerobot-eval \
  --policy.path=HuggingFaceVLA/smolvla_libero \
  --policy.device=cuda \
  --env.type=libero \
  --env.task=libero_object \
  --env.task_ids='[0]' \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --eval.recording=true \
  --output_dir=outputs/rolloutlab_libero
```

**Version caveat:** LeRobot updates quickly. These args reflect the current evaluation code and docs inspected in early Dec 2026 but this exact run has **not** been exercised in a Linux GPU environment. If the policy raises missing `observation.images.*` errors, check its expected input mapping in your installed version and the official LIBERO documentation; don't silently rename keys. You can omit `--env.task_ids` to evaluate more tasks if unsupported.

Do not add `--eval.recording_repo_id` unless you intend to upload to Hugging Face Hub, since the current eval code can push when it is provided. The default recording repo id is `eval_recording`, stored locally.

## 2) Verify genuine recordings were created

```bash
find outputs/rolloutlab_libero/recordings -path '*/meta/info.json' -print
find outputs/rolloutlab_libero -name 'eval_info.json' -print
```

The recording location for each task can vary with LeRobot's internal grouping, so use the `find` result rather than guessing. `eval_info.json` holds benchmark outcomes. Treat the logged outcome as source-derived only when you can match a particular task and episode unambiguously. Check the video/camera outputs.

## 3) Export from LeRobotDataset to portable JSON

Copy the `real_vla/` package from this project to your LeRobot environment. From the RolloutLab project root, using the *actual* dataset path from step 2:

```bash
python -m real_vla.export \
  --root /absolute/path/to/recordings/your_task \
  --repo-id eval_recording \
  --episode 0 \
  --policy HuggingFaceVLA/smolvla_libero \
  --task 'Paste exact evaluated task instruction here' \
  --outcome unknown \
  --output real_vla/output/smolvla_libero_episode0.json
```

Replace `--outcome unknown` with `success` or `failure` **only after verifying its metric for the same episode**. Supply the exact instruction from recorded task metadata or task descriptions, rather than making one up.

The exporter reads LeRobotDataset via its public Python API and compresses camera images into local embedded JPEGs. It preserves state/action native units and does **not** invent any predicted multi-action chunks, execution deltas or failure attributions.

## 4) Open in the RolloutLab inspector

Download/open `real_vla/RolloutLab_Real_VLA_Inspector.html` (no server) and click **Load recording** to select the JSON export. Scrub both cameras, inspect state/action channels, and select one channel to chart.

For a comparison, export a second genuine episode and click **Load reference**. The viewer aligns *state vectors* using DTW. The alignment is a diagnostic visual and does not identify a causal failure point or compare differently normalized action units.

The built-in **Load test fixture** button is an explicitly synthetic recording used only to validate UI behavior.

## 5) Next engineering milestone after one real run

Instrument LeRobot policy inference so we record the *entire predicted action chunk*, its issuance time, the selected action actually passed to the environment, and raw next-state. A stock recorded LeRobot dataset may contain only observations and postprocessed action vectors, so we cannot claim to know the original model's unexecuted future predictions from those recordings alone.

**Proposed experiment:** same LIBERO task & seed, compare normal camera freshness to deliberately stale images for a fixed number of frames, keeping control/model versions identical, then look at episode outcomes and action traces. Only interpret results after verifying both runs actually executed and collecting sufficient repetitions.

## References

- [LeRobot LIBERO guide](https://huggingface.co/docs/lerobot/libero)
- [LeRobot dataset v3](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)
- [SmolVLA LIBERO checkpoint](https://huggingface.co/HuggingFaceVLA/smolvla_libero)
- [LeRobot evaluator source](https://github.com/huggingface/lerobot/blob/main/src/lerobot/scripts/lerobot_eval.py)
