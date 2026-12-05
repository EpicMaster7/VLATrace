"""Export a real LeRobotDataset episode to a portable RolloutLab VLA trace.

Only recorded quantities are exported. We never infer policy-internal action
chunks, a motor command/execution gap, or a success label from raw observations.
Compatible with datasets implementing LeRobotDataset's public __getitem__ API.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


FORMAT = "rolloutlab-lerobot-recording-v1"


def _values(x: Any) -> list[float]:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    a = np.asarray(x, dtype=np.float64).ravel()
    if not a.size or not np.isfinite(a).all():
        raise ValueError("State/action must be a finite nonempty numeric vector")
    return [float(v) for v in a]


def _image_url(x: Any, max_side=256, quality=72) -> str:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    a = np.asarray(x)
    if a.ndim != 3:
        raise ValueError(f"Expected HWC or CHW camera image, got shape {a.shape}")
    if a.shape[0] in (1, 3, 4) and a.shape[-1] not in (1, 3, 4):
        a = np.moveaxis(a, 0, -1)
    if a.dtype != np.uint8:
        a = (np.clip(a, 0, 1) * 255.0).round().astype(np.uint8)
    if a.shape[-1] == 1:
        a = a[:, :, 0]
    im = Image.fromarray(a).convert("RGB")
    im.thumbnail((max_side, max_side))
    out = io.BytesIO()
    im.save(out, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode("ascii")


def export_dataset(dataset: Any, *, repo_id: str, episode_id: int, task: str = "", outcome: str = "unknown",
                   policy: str = "unknown", stride: int = 1, max_frames: int = 500,
                   max_image_side: int = 256) -> dict:
    """Works on actual LeRobotDataset or a LeRobot-shaped test fixture.

    Prefer dataset created with episodes=[episode_id]. Frames are filtered by
    episode_index to prevent accidental mixing of episodes. Assumes single
    episode if the item lacks an episode_index (legacy/fixtures only).
    """
    if outcome not in ("success", "failure", "unknown"):
        raise ValueError("outcome must be success, failure or unknown")
    if stride < 1 or max_frames < 1 or max_image_side < 32:
        raise ValueError("Invalid subsampling/image parameters")
    frames = []
    camera_names: set[str] = set()
    all_keys: set[str] = set()
    seen = 0
    fps = float(getattr(getattr(dataset, "meta", None), "fps", 30))
    for idx in range(len(dataset)):
        sample = dataset[idx]
        if "episode_index" in sample:
            v = sample["episode_index"]
            if hasattr(v, "item"):
                v = v.item()
            if int(v) != episode_id:
                continue
        if seen % stride:
            seen += 1
            continue
        seen += 1
        if not ("observation.state" in sample and "action" in sample):
            raise KeyError("LeRobot sample must contain observation.state and action")
        state = _values(sample["observation.state"])
        action = _values(sample["action"])
        name_list = [k for k in sample if k.startswith("observation.images.") or k in ("observation.image",)]
        camera_names.update(name_list)
        all_keys.update(sample)
        if "timestamp" in sample:
            value = sample["timestamp"]
            ts = float(value.item() if hasattr(value,"item") else value)
        else:
            ts = (seen - 1) / fps
        if not math.isfinite(ts):
            raise ValueError("Nonfinite timestamp")
        obs_images = {k: _image_url(sample[k], max_side=max_image_side) for k in name_list}
        frame_index_value = sample.get("frame_index", seen-1)
        if hasattr(frame_index_value,"item"):
            frame_index_value = frame_index_value.item()
        frames.append({"step":len(frames), "source_frame_index":int(frame_index_value),
                       "timestamp":ts, "state":state, "action":action, "images":obs_images})
        if len(frames) >= max_frames:
            break
    if not frames:
        raise ValueError(f"No frames found for episode {episode_id}")
    return {
        "format":FORMAT,
        "provenance":{"kind":"lerobot-dataset-recording","dataset_repo_id":repo_id,"episode_index":episode_id,
                      "model_checkpoint":policy,"environment": "not specified", "exporter":"rolloutlab.real_vla.export"},
        "task":task or "Instruction not provided in export",
        "outcome":outcome, "fps":fps, "state_units":"dataset-native (unmodified)",
        "action_units":"dataset-native (unmodified)",
        "what_is_recorded":"recorded action values, proprioceptive state, camera observations, timestamps",
        "what_is_not_recorded":"policy internal multi-step action chunks; observed execution displacement; causal failure labels",
        "state_dimensions":len(frames[0]["state"]),"action_dimensions":len(frames[0]["action"]),
        "cameras": sorted(camera_names),"frames":frames,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-id", default="eval_recording",help="Dataset repo ID assigned during LeRobot recording")
    ap.add_argument("--root",help="Path to LeRobot recorded dataset root (meta/info.json within)")
    ap.add_argument("--episode",type=int,default=0)
    ap.add_argument("--task",default="")
    ap.add_argument("--outcome",choices=["success","failure","unknown"],default="unknown")
    ap.add_argument("--policy",default="HuggingFaceVLA/smolvla_libero")
    ap.add_argument("--stride",type=int,default=1)
    ap.add_argument("--max-frames",type=int,default=500)
    ap.add_argument("--image-side",type=int,default=256)
    ap.add_argument("--output",required=True)
    args = ap.parse_args()
    try:
        from lerobot.datasets import LeRobotDataset
    except ImportError as e:
        raise SystemExit("Install LeRobot in your Linux environment: pip install -e '.[libero,smolvla]' ") from e
    kwargs = {"episodes":[args.episode]}
    if args.root: kwargs["root"] = args.root
    dataset = LeRobotDataset(args.repo_id, **kwargs)
    obj = export_dataset(dataset,repo_id=args.repo_id,episode_id=args.episode,
                         task=args.task,outcome=args.outcome,policy=args.policy,
                         stride=args.stride,max_frames=args.max_frames,max_image_side=args.image_side)
    out=Path(args.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(obj,separators=(",",":")))
    print(f"Exported {len(obj['frames'])} observed frames and {len(obj['cameras'])} cameras to {out}")
    print("No internal predicted multi-step chunks or next-state execution gaps inferred.")


if __name__ == "__main__":
    main()
