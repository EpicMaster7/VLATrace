# Live demo (60-90 seconds)

1. Open `demos/real_failure_comparison.html` in Chrome. Offline, no Colab required.
2. Reference: success, seed **1001**. Comparison: failure, seed **1003**. Alignment: **Same timestep**.
3. Explain agent and wrist camera streams for both runs, plus 8D state / 7D selected action charts.
4. Press **Jump to 0.10 separation**. Frame 74 = 3.70 simulated seconds. Heuristic, not failure onset.
5. Scrub to about 7 seconds and examine visual motion and the state chart.
6. Optionally switch to DTW to account for different pacing. Return to Same timestep.
7. Compare seed 1002 (success) to show ordinary successful trajectories also differ.
8. Explain missing full predicted future action chunks and causal labels as next steps.
