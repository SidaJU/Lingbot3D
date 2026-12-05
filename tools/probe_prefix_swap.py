#!/usr/bin/env python3
"""Probe whether the policy action head actually reads the gs_3d prefix.

Fixed: images, language, state, action noise, timestep.
Swapped: only the 1024-token gs_3d prefix embedding.
Compare action deltas against a same-prefix different-noise baseline.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server
from lingbotvla.data import build_vla_dataset
from lingbotvla.models.auto import build_processor
from lingbotvla.models.vla.lingbot_vla.configuration_lingbot_vla import LingbotVLAV2Config


def parse_cli():
    p = argparse.ArgumentParser()
    p.add_argument("--hf_ckpt", required=True)
    p.add_argument("--config_yaml", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--num_pairs", type=int, default=20)
    p.add_argument("--pairs_json", default=None,
                   help="Optional JSON file with explicit [a, b] global sample index pairs.")
    p.add_argument("--valid_action_dim", type=int, default=None,
                   help="If set, compute action deltas only on the first N real action dims.")
    p.add_argument("--block_gs3d_to_action", action="store_true",
                   help="Also probe with suffix-to-gs_3d attention blocked in the action expert.")
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def to_device(batch, device, dtype):
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            if k in ("images", "pil_images", "state"):
                v = v.to(device=device, dtype=dtype)
            else:
                v = v.to(device=device)
            if k == "pil_images" and v.ndim == 4:
                v = v.unsqueeze(0)  # [V,C,H,W] -> [B,V,C,H,W]
            if k == "images" and v.ndim == 3:
                v = v.unsqueeze(0)
            if k == "img_masks" and v.ndim == 1:
                v = v.unsqueeze(0)
            if k == "state" and v.ndim == 1:
                v = v.unsqueeze(0)
            if k == "lang_tokens" and v.ndim == 1:
                v = v.unsqueeze(0)
            if k == "lang_masks" and v.ndim == 1:
                v = v.unsqueeze(0)
            out[k] = v
        else:
            out[k] = v
    return out


def main():
    cli = parse_cli()
    out = Path(cli.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(cli.device)
    dtype = torch.bfloat16

    raw = yaml.safe_load(open(cli.config_yaml))
    model_config = LingbotVLAV2Config.from_pretrained(cli.hf_ckpt)
    data_cfg = raw["data"]
    data_cfg["chunk_size"] = raw["train"].get("chunk_size", 50)
    args = SimpleNamespace(data=SimpleNamespace(**data_cfg))
    # build_vla_dataset 需要 dataset_config 的属性访问
    for k, v in data_cfg.items():
        setattr(args.data, k, v)

    tokenizer_path = raw["model"].get("tokenizer_path") or getattr(model_config, "tokenizer_path", None)
    processor = build_processor(tokenizer_path)
    ds = build_vla_dataset(
        args.data, model_config, model_config, processor,
        do_nomalize=True, return_item=False, use_depth_align=True,
    )
    print(f"[probe] dataset len={len(ds)}", flush=True)

    server = LingbotVLAv2Server(
        path_to_pi_model=cli.hf_ckpt,
        use_fp32=False, use_bf16=True, use_compile=False,
    )
    vla = server.vla
    model = vla.model
    model.eval()
    pair_specs = None
    if cli.pairs_json:
        raw_pairs = json.load(open(cli.pairs_json))
        if isinstance(raw_pairs, dict):
            raw_pairs = raw_pairs["pairs"]
        def _sample_idx(value):
            if isinstance(value, dict):
                return int(value["global_index"])
            return int(value)

        pair_specs = []
        for spec in raw_pairs:
            if isinstance(spec, dict):
                pair_specs.append(spec)
            else:
                pair_specs.append({"a": int(spec[0]), "b": int(spec[1])})
        sample_indices = []
        for spec in pair_specs:
            sample_indices.extend([_sample_idx(spec["a"]), _sample_idx(spec["b"])])
        print(f"[probe] explicit pairs={len(pair_specs)} indices={sample_indices}", flush=True)
        samples = []
        for idx in sample_indices:
            batch = ds.getdata(int(idx))
            samples.append(to_device(dict(batch), device, dtype))
    else:
        # Use a single task's dataset so prefix-swap pairs share task/instruction.
        # VLADataset.getitem() already applies feature_transform (normalized batch).
        task_ds = ds._datasets[0]
        n = len(task_ds)
        print(f"[probe] task={task_ds.data_name} frames={n}", flush=True)

        indices = np.linspace(0, n - 1, min(cli.num_pairs * 2, n), dtype=int)
        samples = []
        for idx in indices:
            batch = task_ds.getitem(int(idx))
            samples.append(to_device(dict(batch), device, dtype))

    results = []
    for pair_i in range(0, len(samples) - 1, 2):
        a, b = samples[pair_i], samples[pair_i + 1]
        with torch.no_grad():
            # A baseline: capture A prefix and action with fixed noise.
            gen = torch.Generator(device=device).manual_seed(12345 + pair_i)
            noise = torch.randn(
                (1, model_config.n_action_steps, model_config.max_action_dim),
                generator=gen, device=device, dtype=dtype,
            )
            act_a = model.sample_actions(
                a["images"], a["img_masks"], a["lang_tokens"], a["lang_masks"],
                a["state"], noise=noise.clone(),
                image_grid_thw=a.get("image_grid_thw"),
                gaussian_rgb_images=a.get("pil_images"),
                capture_gs3d=True,
            )
            gs_a = model._captured_gs3d.clone()

            # B baseline: capture B prefix with its own fixed noise (separate seed).
            gen_b = torch.Generator(device=device).manual_seed(54321 + pair_i)
            noise_b = torch.randn_like(noise)
            gen_b.manual_seed(54321 + pair_i)
            noise_b = torch.randn(
                noise.shape, generator=gen_b, device=device, dtype=dtype
            )
            act_b = model.sample_actions(
                b["images"], b["img_masks"], b["lang_tokens"], b["lang_masks"],
                b["state"], noise=noise_b.clone(),
                image_grid_thw=b.get("image_grid_thw"),
                gaussian_rgb_images=b.get("pil_images"),
                capture_gs3d=True,
            )
            gs_b = model._captured_gs3d.clone()

            act_block = None
            if cli.block_gs3d_to_action:
                act_block = model.sample_actions(
                    a["images"], a["img_masks"], a["lang_tokens"], a["lang_masks"],
                    a["state"], noise=noise.clone(),
                    image_grid_thw=a.get("image_grid_thw"),
                    gaussian_rgb_images=a.get("pil_images"),
                    block_gs3d_to_action=True,
                )

            # Swap: A observation + A noise, but B prefix.
            override_before = int(getattr(model, "_gs3d_override_count", 0))
            act_swap = model.sample_actions(
                a["images"], a["img_masks"], a["lang_tokens"], a["lang_masks"],
                a["state"], noise=noise.clone(),
                image_grid_thw=a.get("image_grid_thw"),
                gaussian_rgb_images=a.get("pil_images"),
                gs3d_override=gs_b,
            )
            override_after = int(getattr(model, "_gs3d_override_count", 0))
            assert override_after == override_before + 1, "gs3d_override did not reach embed_prefix"

            # Zero-prefix sanity: A observation + zeroed prefix + A noise.
            act_zero = model.sample_actions(
                a["images"], a["img_masks"], a["lang_tokens"], a["lang_masks"],
                a["state"], noise=noise.clone(),
                image_grid_thw=a.get("image_grid_thw"),
                gaussian_rgb_images=a.get("pil_images"),
                gs3d_override=torch.zeros_like(gs_a),
            )
            act_zero_f = act_zero.float().cpu()

            # Noise baseline: A prefix, different noise.
            gen_n = torch.Generator(device=device).manual_seed(99999 + pair_i)
            noise_n = torch.randn(
                noise.shape, generator=gen_n, device=device, dtype=dtype
            )
            act_noise = model.sample_actions(
                a["images"], a["img_masks"], a["lang_tokens"], a["lang_masks"],
                a["state"], noise=noise_n.clone(),
                image_grid_thw=a.get("image_grid_thw"),
                gaussian_rgb_images=a.get("pil_images"),
            )

            act_a_f = act_a.float().cpu()
            act_swap_f = act_swap.float().cpu()
            act_zero_f = act_zero.float().cpu()
            act_noise_f = act_noise.float().cpu()
            act_block_f = act_block.float().cpu() if act_block is not None else None
            save_payload = {
                "act_a": act_a_f.numpy(),
                "act_swap": act_swap_f.numpy(),
                "act_zero": act_zero_f.numpy(),
                "act_noise": act_noise_f.numpy(),
            }
            if act_block_f is not None:
                save_payload["act_block"] = act_block_f.numpy()
            np.savez(out / f"actions_pair_{pair_i}.npz", **save_payload)
            metric_dim = int(cli.valid_action_dim or act_a_f.shape[-1])
            act_a_m = act_a_f[..., :metric_dim]
            act_swap_m = act_swap_f[..., :metric_dim]
            act_zero_m = act_zero_f[..., :metric_dim]
            act_noise_m = act_noise_f[..., :metric_dim]
            denom = act_a_m.norm().clamp_min(1e-6)
            delta_swap = (act_swap_m - act_a_m).norm() / denom
            delta_zero = (act_zero_m - act_a_m).norm() / denom
            delta_noise = (act_noise_m - act_a_m).norm() / denom
            delta_block = None
            if act_block_f is not None:
                delta_block = (act_block_f[..., :metric_dim] - act_a_m).norm() / denom
            cos_swap = torch.nn.functional.cosine_similarity(
                act_swap_m.flatten(), act_a_m.flatten(), dim=0
            ).item()
            cos_noise = torch.nn.functional.cosine_similarity(
                act_noise_m.flatten(), act_a_m.flatten(), dim=0
            ).item()
            prefix_delta = (gs_a.float() - gs_b.float()).norm() / gs_a.float().norm().clamp_min(1e-6)

            rec = {
                "pair": pair_i,
                "meta": pair_specs[pair_i // 2] if pair_specs is not None else None,
                "delta_swap": float(delta_swap),
                "delta_zero": float(delta_zero),
                "delta_noise": float(delta_noise),
                "delta_block": None if delta_block is None else float(delta_block),
                "ratio": float(delta_swap / max(delta_noise.item(), 1e-6)),
                "cos_swap": cos_swap,
                "cos_noise": cos_noise,
                "prefix_delta": float(prefix_delta),
                "gs_a_norm": float(gs_a.float().norm()),
                "gs_b_norm": float(gs_b.float().norm()),
            }
            results.append(rec)
            print(json.dumps(rec), flush=True)

    summary = {
        "num_pairs": len(results),
        "mean_delta_swap": float(np.mean([r["delta_swap"] for r in results])),
        "mean_delta_zero": float(np.mean([r["delta_zero"] for r in results])),
        "mean_delta_noise": float(np.mean([r["delta_noise"] for r in results])),
        "mean_delta_block": (
            float(np.mean([r["delta_block"] for r in results]))
            if all(r["delta_block"] is not None for r in results) else None
        ),
        "mean_ratio": float(np.mean([r["ratio"] for r in results])),
        "median_ratio": float(np.median([r["ratio"] for r in results])),
        "frac_ratio_gt_2": float(np.mean([r["ratio"] > 2 for r in results])),
        "mean_prefix_delta": float(np.mean([r["prefix_delta"] for r in results])),
    }
    (out / "summary.json").write_text(json.dumps({"summary": summary, "pairs": results}, indent=2))
    print("[probe] SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
