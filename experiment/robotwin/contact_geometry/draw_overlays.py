from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import subprocess

import numpy as np


def load_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main():
    parser = ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--window-steps", type=int, default=15)
    args = parser.parse_args()
    run = args.run_dir
    summary = json.loads((run / "summary.json").read_text())
    frames = load_rows(run / "frames.jsonl")
    contacts = load_rows(run / "contacts.jsonl")
    by_step = defaultdict(list)
    for point in contacts:
        if point["impulse_norm"] > 0.0:
            by_step[point["physics_step"]].append(point)
    episode = summary["episode"]
    output = run / "overlays"
    output.mkdir(exist_ok=True)
    from PIL import Image, ImageDraw
    n = 0
    for row in frames:
        i = row["raw_frame_index"]
        points = [v for step in range(max(0, row["physics_step"] - args.window_steps + 1),
                                      row["physics_step"] + 1) for v in by_step[step]]
        if not points:
            continue
        out = output / f"frame{i:04d}.png"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-threads", "1",
                        "-i", str(run / "video" / f"episode{episode}.mp4"),
                        "-vf", f"select=eq(n\\,{i})", "-frames:v", "1", str(out)], check=True)
        if not out.is_file():
            continue
        img = Image.open(out).convert("RGB")
        draw = ImageDraw.Draw(img)
        camera = np.asarray(row["extrinsic_cv"])[:3, :]
        K = np.asarray(row["intrinsic_cv"])
        for point in points:
            world = np.append(point["position_world"], 1.0)
            local = np.linalg.solve(np.asarray(point["link_to_world"]), world)
            current = np.asarray(row["links_to_world"][point["target_link"]]) @ local
            xyz = camera @ current
            if xyz[2] <= 0:
                continue
            projected = K @ xyz
            x, y = projected[:2] / projected[2]
            if 0 <= x < img.width and 0 <= y < img.height:
                color = "lime" if point["hand"] == "left" else "cyan"
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline=color, width=2)
        img.save(out)
        n += 1
        if n >= 12:
            break
    print(f"{n} overlay frames in {output}; left=green, right=cyan")


if __name__ == "__main__":
    main()
