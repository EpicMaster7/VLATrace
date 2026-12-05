from pathlib import Path
from app.simulator import generate_all
for ep in generate_all(Path(__file__).resolve().parents[1]/'data'):
    print(f"{ep['id']:8} {ep['outcome']:8} {ep['summary']['steps']} frames")
