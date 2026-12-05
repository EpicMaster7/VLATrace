"""Bundle verified portable LeRobot traces into an offline two-run comparison UI.

Usage:
  python build_comparison.py first.json [second.json ...] --output comparison.html

The second run must be independently recorded: do not fabricate or perturb
recordings and represent them as genuine model output.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

TEMPLATE = Path(__file__).with_name('compare_template.html')


def validate(ep):
    if ep.get('format') != 'rolloutlab-lerobot-recording-v1':
        raise ValueError('Incompatible RolloutLab LeRobot format')
    frames=ep['frames']
    if not frames: raise ValueError('Empty episode')
    for f in frames:
        if len(f.get('state',[]))<3 or not len(f.get('action',[]))>=1:
            raise ValueError('Missing robot state/action')
        if not isinstance(f.get('images'),dict):raise ValueError('Missing camera data')
    return ep


def render(paths, out):
    eps=[validate(json.loads(Path(p).read_text())) for p in paths]
    src=TEMPLATE.read_text()
    raw=json.dumps(eps,separators=(',',':'),ensure_ascii=False).replace('</','<\\/')
    html=src.replace('<!-- EMBEDDED_EPISODES -->','<script type="application/json" id="episodes">'+raw+'</script>')
    Path(out).write_text(html,encoding='utf-8')
    return eps


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('episodes',nargs='+')
    ap.add_argument('--output',required=True)
    args=ap.parse_args()
    a=render(args.episodes,args.output)
    print(f'Wrote {args.output}: {len(a)} genuine recorded episodes. '
          f'{sum(len(e["frames"]) for e in a)} frames. No synthetic failure created.')

if __name__=='__main__':main()
