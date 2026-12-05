# Recorded datasets

`datasets/original_seed1000.zip`: user's first successful single-episode LeRobot `lerobot-eval` recording, Parquet state/actions and two MP4 camera videos.

`datasets/followup_seeds1001_1003.zip`: three subsequent independent single-episode LeRobot evaluations (two successes and one failure).

`datasets/portable_followup_traces.zip`: JSON with embedded camera frames used to build self-contained HTML (seeds 1001-1003).

`datasets/portable_seed1000.json`: imported first successful trace for comparison.

Dataset features include `observation.images.image`, `observation.images.image2`, `observation.state` ([8]), `action` ([7]), `next.reward`, `next.success`, `next.done`, timestamps and indices.

`demos/real_failure_comparison.html` already embeds all four converted traces, so users need not download raw data merely to view the demo.
