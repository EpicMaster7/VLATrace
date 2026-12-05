"""Regenerate synthetic test episodes and emit a small, reproducible experiment report."""
from pathlib import Path
import csv, sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.simulator import generate_all
from app.analysis import diagnostics,dtw_align

episodes=generate_all(ROOT/'data')
byid={e['id']:e for e in episodes}
rows=[]
for e in episodes:
    cmp=dtw_align(byid['clean'],e)
    flags=diagnostics(e)
    rows.append({
        'id':e['id'],'scenario':e['title'],'outcome':e['outcome'],
        'steps':len(e['frames']),'duration_s':e['summary']['duration_sec'],
        'chunks':len(e['chunks']),'mean_action_gap':e['summary']['mean_action_gap'],
        'max_observation_gap':e['summary']['max_observation_gap'],
        'dtw_mean_distance_to_clean':cmp['mean_aligned_distance'],
        'dtw_divergence_heuristic_step':cmp['first_sustained_divergence_step'],
        'first_diagnostic':flags[0]['title'],'first_flag_step':flags[0]['first_step']
    })
report=ROOT/'reports';report.mkdir(exist_ok=True)
with (report/'synthetic_experiment_results.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
lines=['# Reproducible synthetic evaluation','',
       'This report describes **5 deterministic scenarios in a 2D kinematic toy simulator with a handwritten controller**. It is not a benchmark of an actual VLA. The deliberate faults have known causes by construction.','',
       '| Scenario | Outcome | Steps | DTW distance to clean | First diagnostic |',
       '|---|---|---:|---:|---|']
for r in rows:
    lines.append(f"| {r['scenario']} | {r['outcome']} | {r['steps']} | {r['dtw_mean_distance_to_clean']:.5f} | {r['first_diagnostic']} @ {r['first_flag_step']} |")
lines += ['','## Experimental interpretation','',
'- **Stale perception:** the object shifts at step 9 while the observation remains outdated. The observation mismatch is flagged at step 9; a planned-versus-actual grasp mismatch appears at step 11. The task times out.',
'- **Observation refresh intervention:** the same object shift happens at step 9, but the simulated observation is refreshed and the queued chunk invalidated so the controller replans. The task completes in 28 steps.',
'- **Actuator under-delivery:** from step 20 onward, simulated actuation executes 29% of the commanded displacement. The command/execution signal flags this at step 20. The DTW heuristic alone does not flag sustained divergence at the current 0.085 threshold.',
'- **Repeat trial:** small deterministic motion noise still permits a successful task and yields a much smaller aligned distance than the stale-perception failure.',
'', '## Limitations','',
'- These are deliberately scripted failure scenarios. Their detection on this dataset does not establish generalization.',
'- The original static world and future chunks are modelled through a 2D kinematic approximation, not visual perception or a dynamics engine.',
'- DTW alignment is descriptive; it cannot infer why a failure occurred. Its weighting and threshold are demo heuristics.',
'- The observation/world mismatch calculation can use simulation ground truth, which may be unavailable on physical robots.',
'', '## Reproduce','', 'Run `python scripts/evaluate.py` and `python -m pytest -q` from the project root.', '']
(report/'RESULTS.md').write_text('\n'.join(lines))
for r in rows:
    print(r['id'],r['outcome'],r['steps'],r['dtw_mean_distance_to_clean'],r['first_diagnostic'])
print('Results ->',report)
