"""RolloutLab follow-up: independent SmolVLA/LIBERO recordings, grouped for inspection.

Designed for a Colab GPU runtime with LeRobot/SmolVLA/LIBERO already installed.
Unlike a single `--eval.n_episodes=N` run, each seed gets a separate output
folder to avoid a reported recording-directory collision in LeRobot.

Example (run in Colab):
  !python /content/colab_record_more.py --seeds 1001 1002 1003
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path('/content/rolloutlab_followup')
CHECKPOINT = 'HuggingFaceVLA/smolvla_libero'


def eval_one(seed: int, *, root: Path, task_id: int = 0) -> dict:
    out = root / f'libero_object_task{task_id}_seed{seed}'
    out.mkdir(parents=True, exist_ok=True)
    summary = out / 'eval_info.json'
    recorded = out / f'recordings/libero_object_{task_id}/meta/info.json'
    if summary.exists() and recorded.exists():
        print(f'\nSeed {seed}: existing completed recording found; skipping.', flush=True)
    else:
        if any(out.iterdir()):
            # Refuse to overwrite a potentially partial recording.
            raise RuntimeError(f'{out} exists but has no complete recording. Rename/move it before retrying.')
        command = [
            'lerobot-eval',
            f'--policy.path={CHECKPOINT}', '--policy.device=cuda',
            '--env.type=libero', '--env.task=libero_object',
            f'--env.task_ids=[{task_id}]', '--env.max_parallel_tasks=1',
            '--eval.batch_size=1', '--eval.n_episodes=1',
            '--eval.recording=true', f'--seed={seed}',
            f'--output_dir={out}',
        ]
        print(f'\nRunning real SmolVLA / LIBERO task {task_id}, seed {seed}', flush=True)
        environment = os.environ.copy()
        environment.update(MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl')
        logfile = out / 'eval_console.log'
        with logfile.open('w', encoding='utf-8') as fp:
            proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, bufsize=1, env=environment)
            assert proc.stdout is not None
            for line in proc.stdout:
                fp.write(line)
                if ('INFO ' in line and ('Making policy' in line or 'Output dir' in line)) or 'pc_success' in line or 'Stepping through' in line:
                    print(line.strip()[:250], flush=True)
            rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f'Evaluation for seed {seed} failed (exit code {rc}); inspect {logfile}. '
                               'Do not mix partial recordings with completed ones.')
    if not (summary.exists() and recorded.exists()):
        raise RuntimeError(f'Evaluation for seed {seed} exited but recording incomplete: {out}')
    obj=json.loads(summary.read_text())
    per_task=obj['per_task'][0]
    eps=per_task['metrics']['per_episode']
    if len(eps)!=1:
        raise RuntimeError(f'Expected one recorded episode for seed {seed}, got {len(eps)}')
    return dict(seed=seed, task_id=task_id, success=bool(eps[0]['success']),
                output_dir=str(out), recorded=True)


def bundle(root: Path, *, name: str = 'rolloutlab_followup') -> Path:
    archive = root.parent / f'{name}.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file():
                z.write(p, arcname=str(Path(name)/p.relative_to(root)))
    print('Saved', archive, round(archive.stat().st_size / 1024 / 1024, 2), 'MB',flush=True)
    return archive


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[1001,1002,1003])
    ap.add_argument('--task-id', type=int, default=0)
    ap.add_argument('--root', type=Path, default=ROOT)
    args=ap.parse_args()
    assert len(set(args.seeds)) == len(args.seeds), 'Unique seeds required'
    args.root.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        try:
            result=eval_one(seed,root=args.root,task_id=args.task_id)
        except Exception as err:
            print('EVALUATION STOPPED:',str(err),file=sys.stderr,flush=True)
            break
        print('RESULT',result,flush=True)
    # Include only verified runs in summary.
    rows=[]
    for d in sorted(args.root.glob('libero_object_task*_seed*')):
        ep=d/'eval_info.json'
        rec=next(d.glob('recordings/libero_object_*/meta/info.json'),None)
        if not ep.exists() or rec is None: continue
        meta=json.loads(ep.read_text())
        rows.append({'directory':d.name, 'success':bool(meta['per_task'][0]['metrics']['per_episode'][0]['success'])})
    (args.root/'run_manifest.json').write_text(json.dumps(rows,indent=2))
    print('\nVerified recordings:',json.dumps(rows,indent=2),flush=True)
    bundle(args.root)

if __name__=='__main__':main()
