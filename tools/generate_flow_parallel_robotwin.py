#!/usr/bin/env python3
"""Parallel pseudo 3D scene-flow sidecar generator for RoboTwin datasets.

Workers call generate_flow_for_robotwin.process_episode for disjoint episodes
and write only episode_*.flow.npz. The parent process writes manifest.json once
per dataset, avoiding concurrent manifest corruption.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve().parent / "generate_flow_for_robotwin.py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_GFR_SPEC = importlib.util.spec_from_file_location("gfr_for_validation", SCRIPT)
if _GFR_SPEC is None or _GFR_SPEC.loader is None:
    raise RuntimeError(f"Cannot load {SCRIPT}")
GFR = importlib.util.module_from_spec(_GFR_SPEC)
_GFR_SPEC.loader.exec_module(GFR)

from lingbotvla.models.vla.geometry.depth_metadata import DepthSidecarIndex  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets-root", type=Path, default=Path("data/datasets"))
    p.add_argument("--depth-root", type=Path, default=Path("data/depth_sidecars"))
    p.add_argument("--camera-root", type=Path, default=Path("data/camera_sidecars"))
    p.add_argument("--output-root", type=Path, default=Path("data/flow_sidecars"))
    p.add_argument("--dataset", action="append", required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--future-stride", type=int, default=49)
    p.add_argument("--future-horizon", type=int, default=5)
    p.add_argument("--max-depth", type=float, default=8.0)
    p.add_argument("--min-depth", type=float, default=0.05)
    p.add_argument("--max-flow-3d", type=float, default=1.0)
    p.add_argument("--max-depth-change", type=float, default=1.0)
    p.add_argument("--flow-consistency", type=float, default=5.0)
    p.add_argument("--min-texture", type=float, default=1.0)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def make_flow_args(cli: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        datasets_root=cli.datasets_root,
        depth_root=cli.depth_root,
        camera_root=cli.camera_root,
        output_root=cli.output_root,
        future_stride=cli.future_stride,
        future_horizon=cli.future_horizon,
        depth_offset=1.0,
        max_depth=cli.max_depth,
        min_depth=cli.min_depth,
        max_flow_3d=cli.max_flow_3d,
        max_depth_change=cli.max_depth_change,
        flow_consistency=cli.flow_consistency,
        min_texture=cli.min_texture,
        episodes=0,
        overwrite=cli.overwrite,
    )


def worker(job: tuple[str, int], flow_args: SimpleNamespace, script_path: str) -> dict:
    spec = importlib.util.spec_from_file_location("gfr_worker", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    name, ep = job
    return mod.process_episode(
        name,
        ep,
        flow_args.datasets_root,
        flow_args.depth_root,
        flow_args.camera_root,
        flow_args.output_root,
        flow_args,
    )


def load_existing_manifest(path: Path) -> dict[int, dict]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out = {}
    for item in payload.get("episodes", []):
        if isinstance(item, dict) and "episode_index" in item:
            out[int(item["episode_index"])] = item
    return out


def main() -> None:
    cli = parse_args()
    flow_args = make_flow_args(cli)
    script_path = str(SCRIPT)
    workers = max(1, int(cli.workers))

    for name in cli.dataset:
        t_start = time.time()
        n_ep = len(DepthSidecarIndex(cli.depth_root / name).frame_counts)
        out_dir = cli.output_root / name
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = out_dir / "manifest.json"
        existing = load_existing_manifest(manifest_path)

        jobs = []
        entries: dict[int, dict] = {}
        for ep in range(n_ep):
            out_path = out_dir / f"episode_{ep:06d}.flow.npz"
            expected_frames = int(DepthSidecarIndex(cli.depth_root / name).frame_counts[ep])
            err = GFR.flow_sidecar_validation_error(
                out_path,
                expected_frames=expected_frames,
                future_stride=cli.future_stride,
                future_horizon=cli.future_horizon,
            )
            if err is None and out_path.is_file() and not cli.overwrite:
                item = existing.get(ep)
                if item is None:
                    item = {
                        "episode_index": ep,
                        "sidecar": out_path.name,
                        "frame_count": expected_frames,
                        "valid_ratio": 0.0,
                    }
                entries[ep] = item
            else:
                if err is not None and out_path.is_file():
                    print(f"[INVALID] {out_path}: {err}; regenerating", flush=True)
                jobs.append((name, ep))

        print(f"[PARALLEL] {name}: episodes={n_ep}, todo={len(jobs)}, workers={workers}", flush=True)
        errors = 0
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(worker, job, flow_args, script_path): job for job in jobs}
            for fut in as_completed(futures):
                job = futures[fut]
                ep = job[1]
                try:
                    info = fut.result()
                except Exception as exc:
                    errors += 1
                    print(f"[ERROR] {name} ep{ep}: {type(exc).__name__}: {exc}", flush=True)
                    continue
                if info.get("skipped"):
                    continue
                entries[ep] = {
                    "episode_index": ep,
                    "sidecar": f"episode_{ep:06d}.flow.npz",
                    "frame_count": info["frames"],
                    "valid_ratio": info["valid_ratio"],
                }
                print(
                    f"[OK] {name} ep{ep:03d} frames={info['frames']} "
                    f"valid={info['valid_ratio']:.3f} t={info['seconds']}s",
                    flush=True,
                )

        payload = {
            "format": "robotwin-pseudo-scene-flow",
            "dataset": name,
            "cameras": ["camera_top"],
            "target_size": [256, 256],
            "future_stride": cli.future_stride,
            "future_horizon": max(1, cli.future_horizon),
            "episodes": [entries[k] for k in sorted(entries)],
        }
        manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(
            f"[DONE] {name}: {len(payload['episodes'])} episodes, errors={errors}, "
            f"elapsed={time.time()-t_start:.1f}s -> {manifest_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
