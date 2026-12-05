# Rollout Lab: Robot Policy Execution Debugger

> **Final proof-of-concept.** Working offline observability and comparison system for **synthetic** robot rollouts. The episodes come from a deterministic **2D kinematic toy simulator and handwritten chunked controller**, **not** a pretrained VLA, LIBERO benchmark, camera feed, or real robot. This distinction is fundamental to the demonstration.

![Prototype screenshot](screenshot-stale-perception.png)

## Demo in seconds

**No setup:** double-click [`offline-demo.html`](offline-demo.html) in a modern browser (Chrome/Firefox/Safari). It includes all five recorded episodes, comparison results, styles and scripts. The *Import JSON* feature requires the API-backed version below; all other controls work in the standalone version.

**Run the full app locally:**

```bash
cd vla-rollout-lab
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn app.server:app --reload --port 8000
```

Open **http://127.0.0.1:8000/**. Python 3.10+ recommended.

### 60-second demo script

1. Start on **Failure · stale perception**, compare against **Nominal pick-and-place**.
2. Click **Jump to Step 9** on the *Observation / world mismatch* diagnostic card. The simulated block moves, but the controller's observed target marker stays behind.
3. Scrub forward: inspect the eight-step predicted action chunk and the missed grasp. The controller predicts it is holding the object; the simulated world shows it is not.
4. Notice that the **command/execution gap remains zero** in this failure. This is a **perception / state-assumption error**, not an actuator error.
5. Switch to **Failure · actuator lag**, jump to step 20. The blue line for command-vs-execution mismatch increases while the observation gap remains zero.
6. Switch to **Recovery · refreshed perception**: the object still shifts at step 9, but a fresh observation invalidates the old action chunk and the task completes in 28 steps.
7. Compare either failure against a successful reference. The **DTW alignment score and heuristic divergence marker** update.

### Implemented features

- Five deterministic, reproducible episode recordings: three successful (including one intervention-based recovery) and two with injected failures.
- End-to-end task world, chunked policy controller, step-by-step state and action capture.
- Frame-by-frame playback (spacebar or buttons), scrub timeline, commanded vs. executed actions.
- Separate perceived object location and true simulated location, demonstrating stale perception.
- Eight-step future action chunk inspector with intended gripper state.
- Diagnostic signal plots: command/execution mismatch and observation/world mismatch.
- Dynamic time warping comparison between failed and successful trajectories of different lengths.
- Flagging of state disagreement, missed grasps, execution gaps, and completion failures.
- Download episode JSON, import compatible JSON into the server-backed viewer.
- API endpoints, schema validation and automated tests.

### What's deliberately not implemented yet

- A pretrained VLA (SmolVLA, OpenVLA, etc.) or actual vision-based inference.
- A real 3D physics simulation or manipulation benchmark (LIBERO, MuJoCo, Isaac Lab).
- Native LeRobot v3 ingestion from Parquet/MP4 and task metadata. Current JSON schema is project-specific and **not LeRobot-compatible**.
- Real video frame synchronization, multi-camera replay, robot hardware, model interpretability or automated causal inference.
- Cloud deployment or handling huge datasets. DTW implementation is O(n×m), appropriate for these short episodes.

## Data model

One episode has:

```
Episode {id, title, task, source, policy, outcome, fps, summary,
         frames: [Frame], chunks: [ActionChunk], events: [Event]}

Frame {step, timestamp,
       observation: {language_instruction, object_xy},
       state: {eef_xy, gripper_closed, holding},
       world: {object_xy, target_xy},
       action: {predicted, executed, gripper_command,
                chunk_id, chunk_offset, expected_eef_xy,
                predicted_holding, mode},
       signals: {translation_error, object_observation_error,
                 grasp_state_mismatch, distance_to_target}}

ActionChunk {id, start_step, observed_object_xy,
             predictions: [{offset, command, grip, predicted_xy,
                            predicted_holding, mode}]}
```

State, model observation, command and executed action are kept separate rather than collapsed into one generic time-series. For actual VLA adapters, the aim would be to preserve task text, images, joint/end-effector state, policy inference timestamps, chunk horizons, queued commands, executed actions, and environment outcomes.

## Architecture

```text
Handwritten chunked controller + 2D kinematic task simulator
                  │
                  ▼
         JSON Episode Recorder
        ┌─────────┴─────────┐
        ▼                   ▼
  Schema / REST API      Analysis engine
  (FastAPI)             - action/vision gaps
        │               - planned/actual grasp
        │               - DTW rollout alignment
        └─────────┬─────────┘
                  ▼
  Browser debugger (HTML/CSS/JS + Canvas + SVG)
  playback • action-chunk view • plots • diagnostics • compare
```

`app/simulator.py` creates episodes with controlled disturbances; `app/analysis.py` computes fault indicators and DTW; `app/schema.py` validates input; `app/server.py` exposes REST endpoints; `static/` contains the UI; `scripts/build_offline.py` makes a standalone no-install demo.

### APIs

| Route | Description |
|---|---|
| `GET /api/episodes` | List recorded episodes and metadata |
| `GET /api/episodes/{id}` | Fetch frames, chunks, events, diagnostics |
| `GET /api/compare/{baseline}/{episode}` | DTW alignment and divergence estimate |
| `POST /api/episodes/import` | Import a validated JSON episode (`{"data":{...}}`) |
| `GET /api/health` | Readiness check |

### What dynamic time warping is doing

The comparison uses a cost over end-effector position, *true simulated* object position and holding status. It then computes a globally aligned path between different-length sequences using dynamic programming, and averages matched frame distances. The first persistent distance crossing the **0.085** threshold is labeled a **heuristic divergence**, not an inferred cause. Alignment can hide or magnify certain differences, so inspect the recorded signals alongside the comparison result.

### Recreate and test

```bash
python -m app.simulator       # overwrites the four sample episodes
python -m pytest -q          # requires pytest, preinstalled in some environments
python scripts/build_offline.py
```

Run `pip install pytest httpx` if test tooling isn't available. All synthetic scenes are generated locally with deterministic seeds.

**Final experiment report:** `python scripts/evaluate.py` generates `reports/synthetic_experiment_results.csv` and `reports/RESULTS.md`, including the new observation-refresh recovery scenario.

**Counterfactual check:** after an injected object shift at step 9, keeping the stale observation causes a failed grasp and timeout (49 steps). Refreshing the observation and invalidating the queued chunk at step 9 produces a completed run (28 steps). These are controlled toy simulation outcomes, not results for a pretrained VLA.

## Next milestones

1. **Integrate real policy execution** using one pretrained VLA in a supported manipulation simulator; separately log **full inference-produced action chunks** and applied actuator commands.
2. **Real observation adapter:** ingest LeRobot v3 low-dimensional Parquet data, camera MP4 and task metadata with precise timestamps. Verify dataset feature conventions and action units.
3. **Evaluation harness:** repeat tasks under controlled variations (object position, distractors, action latency), compute task success and execution mismatch by policy version.
4. **Comparison quality:** align task phases or subtasks, characterize DTW false-positive/negative patterns, and use labeled failures to validate diagnostics.

## Relevant technology and standards

- LeRobot v3 format: https://huggingface.co/docs/lerobot/lerobot-dataset-v3
- LeRobot / LIBERO simulation guide: https://huggingface.co/docs/lerobot/main/en/libero
- SmolVLA documentation: https://github.com/huggingface/lerobot/blob/main/docs/source/smolvla.mdx
- Rerun robotics viewer: https://rerun.io/
- Foxglove robotics visualization: https://foxglove.dev/

## Honest status for a capstone midpoint review

**Demonstrated:** synthetic rollout generation, recording, state/action distinction, fault scenarios, playback UI, DTW analysis, API and tests.

**In progress / next:** actual pretrained VLA, physics simulation, image/video synchronization, LeRobot interoperability. The current prototype validates the debugger's core interaction and data contract before integrating larger robotics dependencies.
