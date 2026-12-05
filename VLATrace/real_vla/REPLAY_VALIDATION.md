# Recorded episode validation

- Source: user uploaded `/content/rolloutlab_eval` archive from Colab run of `HuggingFaceVLA/smolvla_libero` on LIBERO Object task 0, seed 1000
- Recording: 165 frames at 20Hz, 2 RGB camera videos, 8D state, 7D selected action
- Task: pick up the alphabet soup and place it in the basket
- Evaluation metadata: 1/1 successful episodes; cannot extrapolate model success rate
- Export checks: timestamps strictly increasing, frame indices 0..164, all states/actions finite, camera frames 165/165 for both streams, reward/success/done at terminal frame
- Browser: Chromium loaded real recording, successfully displayed camera images and state/action vectors, scrubbed to final frame and displayed success, switched plotted signal with zero JS page errors
- Warning: action values are recorded outputs passed to the environment; unexecuted future action chunks are not stored in the dataset
