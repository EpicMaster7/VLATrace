# Provenance and scope

**Original project name:** RolloutLab. **Working GitHub name:** VLATrace.

- **Initial synthetic build:** `RolloutLab_Final_Source.zip` and `RolloutLab_Real_SmolVLA_Integrated.zip` contain the Python simulator, FastAPI service, diagnostic analysis, browser frontend, tests, and synthetic JSON episodes. Deliberate stale-vision and actuator-under-delivery faults are controlled toy scenarios.
- **Learned waypoint stage:** `RolloutLab_VLA_Source.zip` and integrated source contain the 1,393-parameter PyTorch visual waypoint selector, synthetic training/ablation programs, generated results, and HTML visualization. This is **not** the pretrained SmolVLA policy.
- **Pretrained VLA stage:** `RolloutLab_Real_VLA_Bridge.zip`, integrated source and the user's Colab session contain LeRobot adapter/export code, and the original seed-1000 recording. The SmolVLA weights were downloaded by LeRobot from `HuggingFaceVLA/smolvla_libero`, not produced or modified in this project.
- **Multiple-run evaluation and comparison:** `RolloutLab_RealVLA_MultiRun_Kit.zip` contains Colab notebook, runner and conversion scripts and browser comparison template. `RolloutLab_Real_SmolVLA_Failure_Kit.zip` contains final paired analysis and offline HTML build. User-supplied `rolloutlab_followup.zip` captures seeds 1001, 1002, 1003; `rolloutlab_portable_traces.zip` includes exported browser-compatible traces.
- **AI assistance:** Many implementation files, experiment scripts, analyses, and documentation were assembled with significant AI coding assistance. Interpret numerical and scientific claims only against stored recordings and controlled tests.

Data limitations: complete 50-step predicted action chunks and causal labels are not in the real LeRobot recordings. The browser debugger compares *selected actions*, not a measured command/execution gap. A configured 0.10 threshold is an exploratory inspection marker, not a validated anomaly detector.

The repository intentionally excludes generated presentation PDFs/PowerPoints and duplicate zip snapshots. It includes each available **unique code component**, its selected reproducibility inputs, and live demo files. Do not infer new code features from design slides.
