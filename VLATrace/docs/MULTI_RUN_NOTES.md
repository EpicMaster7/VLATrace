# RolloutLab: Real SmolVLA Multi-Run Investigation

## Verified current result

- The genuine user-recorded `HuggingFaceVLA/smolvla_libero` policy was evaluated in the physics-based `libero_object` benchmark, task ID 0, with seed 1000.
- It completed **1 / 1** evaluation episode: 165 recorded frames at 20 Hz, two real simulation camera streams, 8D robot state, and 7D environment action vectors.
- Original raw data is preserved in `RolloutLab_Real_SmolVLA_Integrated.zip` from the previous delivery. This package includes a copy of the already converted first episode in the offline viewer.

## What has been newly built

1. `RolloutLab_Collect_More_Episodes.ipynb`: self-contained Colab notebook that records task 0 with seeds 1001, 1002, 1003. Each evaluation runs independently in its own output directory. **This notebook has NOT been run on the user's Colab GPU yet.**
2. `colab_record_more.py`: reproducible command-line batch wrapper, validates the actual recorder output, prints success/failure from `eval_info.json`, preserves output logs, and archives all completed recordings.
3. `colab_convert_recordings.py`: reads actually recorded Parquet/MP4 data (using Colab `pandas` and `av`) into a portable JSON episode for the comparison viewer.
4. `SmolVLA_Comparison.html`: fully offline, verified in Chromium with the authentic 165-frame success episode. Accepts further portable JSON recordings, plays side-by-side camera streams, aligns different-duration robot runs using end-effector DTW, and plots action/state channels.
5. `build_comparison.py`: rebuilds this HTML from verified portable LeRobot JSON files.

## Exactly what to do in the already-configured Colab runtime

1. In Colab, choose `File → Upload notebook`, select `RolloutLab_Collect_More_Episodes.ipynb`.
2. Make sure Runtime → Change runtime type has an NVIDIA T4 (or other CUDA GPU). **Use the already configured environment** with LeRobot and LIBERO installed, or rerun your setup cells in this new notebook's runtime if it is a separate session.
3. Run the notebook cells. The first batch cell records three separate evaluations with different seeds, using `--eval.recording=true` and unique output folders. The notebook automatically exports `/content/rolloutlab_followup.zip`.
4. Run the conversion cell to create `/content/rolloutlab_portable_traces.zip`. That archive contains separate `.json` files with actual recorded camera/state/action streams.
5. Unzip the portable traces on your Mac and click **Load recorded JSON** in `SmolVLA_Comparison.html` to load each one.
6. Upload the new follow-up ZIP to ChatGPT for an integrated reproducible report and comparison of genuine model behavior. Keep the original seed-1000 archive unchanged.

## Research goal

**Does the same pretrained VLA behave differently across task initializations, and can RolloutLab expose where the trajectories diverge?**

Only compare like-for-like tasks with the same instruction. Changing the task ID creates a different benchmark and should be labeled separately.

## Interpretation boundaries

- Three new seeds are not guaranteed to fail. If every run succeeds, report that. A small experiment does not establish benchmark-level reliability.
- The dataset's `action` column contains actions selected for execution, not a record of *all* the VLA's future action-chunk candidates. `chunk_size=50` in the policy configuration does not prove that the 50 internally predicted actions were recorded.
- DTW aligns end-effector position trajectories across different speeds. It does not identify model causation by itself and cannot distinguish a perception fault from an actuator fault without more ground-truth instrumentation.
- All camera images in this HTML are reduced-resolution previews of real recorded simulation video, not fabricated frames. Original video data should be preserved in the archived recordings.
- The comparison viewer is browser-verified with the first genuine episode; multi-run support has been smoke-tested internally with a duplicated fixture *for testing only*. No second independent real episode has been presented or claimed.

## Known external issue

LeRobot has a reported issue with `eval.recording=true`, `eval.batch_size=1`, and multiple sequential batches in the same evaluator invocation (GitHub issue #4530). The batch wrapper creates one evaluation job and one output directory per seed to avoid mixing recordings or colliding file paths.

Official documentation: https://huggingface.co/docs/lerobot/libero
GitHub issue: https://github.com/huggingface/lerobot/issues/4530
