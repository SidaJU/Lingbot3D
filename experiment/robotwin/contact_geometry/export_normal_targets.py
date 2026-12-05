"""Cache MoGe top-view normal targets from the actual LeRobot training images."""
import argparse
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch
from torchvision.transforms import Resize

from export_contact_sidecar import save_sidecar


def images_by_episode(root, image_key, batch_size, selected):
    episode = None
    frames = []
    seen = set()
    for path in sorted((root / "data").rglob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=batch_size, columns=["episode_index", "frame_index", image_key],
        ):
            for ep, index, image in zip(batch[0].to_pylist(), batch[1].to_pylist(), batch[2]):
                if ep != episode:
                    if frames:
                        yield episode, frames
                    if ep in seen or index != 0:
                        raise ValueError(f"LeRobot data are not stored in contiguous episode order at {ep}/{index}")
                    frames = []
                    episode = ep
                    seen.add(ep)
                if selected is not None and ep not in selected:
                    continue
                if index != len(frames):
                    raise ValueError(f"Unexpected LeRobot frame index {ep}/{index}")
                content = image.as_py()["bytes"]
                if not content:
                    raise ValueError(f"Top RGB for {ep}/{index} is not embedded in the parquet")
                frames.append(content)
    if frames:
        yield episode, frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lerobot-root", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--moge-source", type=Path, default=(
        Path(__file__).resolve().parents[3] / "lingbotvla/models/vla/vision_models/MoGe"
    ))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-key", default="observation.images.cam_high")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--episodes", type=int, nargs="+")
    args = parser.parse_args()

    sys.path.insert(0, str(args.moge_source.resolve()))
    from moge.model.v2 import MoGeModel

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    model = MoGeModel.from_pretrained(args.teacher).eval().to(args.device)
    resize = Resize((args.image_size, args.image_size))
    selected = set(args.episodes) if args.episodes else None
    for ep, frames in images_by_episode(args.lerobot_root, args.image_key, args.batch_size, selected):
        path = args.output_dir / f"episode_{ep:06d}.normal.npz"
        if path.exists():
            continue
        parts = []
        for i in range(0, len(frames), args.batch_size):
            decoded = []
            for content in frames[i:i + args.batch_size]:
                with Image.open(BytesIO(content)) as image:
                    rgb = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)
                decoded.append(resize(rgb).float().div_(255))
            images = torch.stack(decoded).to(args.device)
            result = model.infer(images, num_tokens=256, resolution_level=3, apply_mask=False,
                                 use_fp16=images.is_cuda)
            normal = result["normal"]
            valid = torch.isfinite(normal).all(dim=-1) & (normal.norm(dim=-1) > 0)
            if result.get("mask") is not None:
                valid = valid & result["mask"]
            normal = torch.where(valid[..., None], normal, 0.0)
            parts.append((normal.clamp(-1, 1) * 127).round().to(torch.int8).cpu().numpy())
        values = np.concatenate(parts)
        save_sidecar(path, dict(coordinate="lerobot", episode_index=ep, camera=args.image_key,
                                teacher=args.teacher.name, normal_q127=values))
        print(f"episode={ep} frames={len(values)} valid_pixels={np.any(values, axis=-1).mean():.4f}",
              flush=True)


if __name__ == "__main__":
    main()
