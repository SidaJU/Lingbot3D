"""Save the per-hand contact predictions alongside each input observation."""
import json
import math
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from PIL import Image

HANDS = ("left", "right")
CAMERAS = {
    "top": "observation.images.cam_high",
    "left_wrist": "observation.images.cam_left_wrist",
    "right_wrist": "observation.images.cam_right_wrist",
}
METRICS = ("contact_probability", "distance_m", "sdf_m")


class ContactRecorder:
    def __init__(self, directory):
        self.root = Path(directory).resolve()
        self.directory = None
        self.index = 0

    def start_episode(self):
        self.root.mkdir(parents=True, exist_ok=True)
        self.directory = Path(mkdtemp(prefix="episode_", dir=self.root))
        (self.directory / "frames").mkdir()
        self.index = 0
        return self.directory

    def record(self, observations, predictions, *, step, reference=None):
        if self.directory is None:
            self.start_episode()
        if reference is not None and len(observations) != 1:
            raise ValueError("An aligned reference must describe one observation")
        with (self.directory / "predictions.jsonl").open("a", encoding="utf-8") as out:
            for i, obs in enumerate(observations):
                row = {
                    "index": self.index,
                    "step": step,
                    "batch_index": i,
                    "instruction": obs.get("task", ""),
                    "predictions": {},
                    "images": {},
                }
                if reference is not None:
                    row["reference"] = reference
                for name in METRICS:
                    if name in predictions:
                        values = map(float, predictions[name][i])
                        row["predictions"][name] = {
                            hand: value if math.isfinite(value) else None
                            for hand, value in zip(HANDS, values, strict=True)
                        }
                map_names = ("contact_probability_map", "distance_map_m", "sdf_map_m")
                if all(name in predictions for name in map_names):
                    path = Path("frames") / f"{self.index:06d}_contact_field.npz"
                    arrays = {name: np.asarray(predictions[name][i], dtype=np.float32) for name in map_names}
                    if "query_depth_map_m" in predictions:
                        arrays["query_depth_map_m"] = np.asarray(predictions["query_depth_map_m"][i], dtype=np.float32)
                    np.savez_compressed(self.directory / path, **arrays)
                    row["contact_field"] = str(path)
                for camera, key in CAMERAS.items():
                    if key not in obs:
                        continue
                    path = Path("frames") / f"{self.index:06d}_{camera}.jpg"
                    image = np.asarray(obs[key], dtype=np.uint8)
                    Image.fromarray(image).save(self.directory / path, quality=92)
                    row["images"][camera] = str(path)
                out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                self.index += 1
