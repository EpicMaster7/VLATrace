# VLATrace

**Multimodal debugging and trajectory comparison for robot policies**  
*Developed as RolloutLab for the VCG Chi Dev capstone (Fall 2026).*  

VLATrace records and examines learned robot policy executions, with synchronized camera views, state/action traces, task outcomes, and paired trajectory analysis. The final browser demo uses **actual pretrained SmolVLA evaluations in LIBERO/MuJoCo**, not fabricated model outputs.

![Real success and failure comparison](assets/real_debugger_ui.png)

## Open the demo

**[Open the final standalone comparison](demos/real_failure_comparison.html)**. Download the HTML and open locally in Chrome; it embeds four recorded LIBERO episodes. Choose seed **1001 (success)** versus seed **1003 (failure)**, select **Same timestep**, and click **Jump to 0.10 separation**. The jump flags an illustrative state-distance crossing at frame 74 (3.70 simulated seconds); **it is not a proven failure onset or root cause**.

The original synthetic and learned-policy UIs are preserved at [`demos/synthetic_debugger.html`](demos/synthetic_debugger.html) and [`demos/learned_waypoint_debugger.html`](demos/learned_waypoint_debugger.html).

## Verified real-model evaluation

The model was **HuggingFaceVLA/smolvla_libero**, evaluated without fine-tuning on LIBERO Object task 0, instruction "pick up the alphabet soup and place it in the basket". LeRobot recorded dual 360×360 RGB streams at **20 Hz**, an **8D proprioceptive state**, a **7D selected action**, and task outcome metadata.

| Seed | Outcome | Recorded frames | Last recorded timestamp |
|:---:|:---|---:|---:|
| 1000 | Success | 165 | 8.20 s |
| 1001 | Success | 175 | 8.70 s |
| 1002 | Success | 189 | 9.40 s |
| 1003 | Failure (step limit) | 280 | 13.95 s |

These **four exploratory runs are not a calibrated success-rate estimate**. The 0.10 Euclidean position threshold highlights one inspection point, not a validated classifier. The recordings do not contain complete predicted future 50-step action chunks or independently established causal failure labels.

## Code layout

```text
app/                  Synthetic 2D simulator, analysis, FastAPI service, schema
static/               Frontend source for API-backed synthetic debugger
learned_vla/          1,393-parameter learned waypoint selector + training/rollout
models/               Small locally trained model checkpoint (not pretrained SmolVLA)
real_vla/             LeRobot record/export adapter, fixture generator, raw-data viewer
scripts/              Synthetic/learned episode generation and evaluation tooling
colab/                SmolVLA LIBERO evaluation notebook and batch/export scripts
comparison/           Multi-episode comparison HTML source and rebuild scripts
demos/                Self-contained HTML demos, including real four-run comparison
datasets/             Original user-run evaluations and portable trace inputs
experiments/          Learned-policy ablation results and figures
tests/                Python unit tests
assets/               Screenshots and real comparison plots
docs/                 Detailed runbooks, historical docs, and provenance
```

## Run the synthetic project

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m app.simulator
python -m uvicorn app.server:app --port 8000
```

Open `http://127.0.0.1:8000`. Rebuild a standalone synthetic demo with `python scripts/build_offline.py`.

## Run the small learned-policy stage

```bash
python -m pip install -r requirements-ml.txt
python -m learned_vla.train --help
python -m pytest -q tests/test_learned_policy.py
```

The small model was trained on 450 generated scenes × four target instructions (1,800 supervised examples). It predicted a 2D waypoint from a 40×40 image and task token; low-level servo/grasp were still scripted. Under 32-trial synthetic ablations, nominal and refreshed-camera runs succeeded 32/32, frozen-camera 14/32, wrong-instruction 8/32, and camera-blackout 0/32. These **do not establish** SmolVLA or physical robot performance.

## Evaluate real SmolVLA in LIBERO

See [`docs/REAL_VLA_RUNBOOK.md`](docs/REAL_VLA_RUNBOOK.md), [`colab/RolloutLab_Collect_More_Episodes.ipynb`](colab/RolloutLab_Collect_More_Episodes.ipynb), and [`colab/record_more.py`](colab/record_more.py). These use LeRobot + an appropriately configured Linux/CUDA/MuJoCo environment; this repository does **not** vendor Hugging Face models, MuJoCo, LIBERO, or their pretrained weights.

## Rebuild the four-run comparison from source traces

```bash
python -m pip install numpy matplotlib
python comparison/build.py \
  --portable datasets/portable_followup_traces.zip \
  --template comparison/compare_template.html \
  --output build
```

The resulting `build/RolloutLab_Real_Failure_Comparison.html` includes all four episodes and can be opened without a server. Original LeRobot Parquet/MP4 evaluations are preserved under `datasets/` for reproduction and inspection.

## Algorithms and scope

- Dual camera, state and selected-action synchronization by recorded frame/time.
- Same-timestep comparison and **DTW** alignment of selected end-effector state channels.
- Configurable first-crossing heuristic on the Euclidean difference between state channels 0–2.
- Synthetic-only diagnostics for deliberately injected observation mismatch and commanded-versus-applied movement.
- **Not implemented:** automatic root-cause attribution for the real failed rollout, all internal SmolVLA action proposals, real robot deployment, measured developer time savings.

## Provenance

This repo consolidates source code and data from the RolloutLab capstone experiments, with implementation and documentation developed using substantial AI assistance. See [`docs/PROVENANCE.md`](docs/PROVENANCE.md) for exact stage/source mapping. SmolVLA, LeRobot, LIBERO and MuJoCo are **external** projects. The original project title was RolloutLab; the resume-facing title VLATrace refers to the same project.

**License:** No open-source license has been chosen. Please select one before inviting external code reuse.
