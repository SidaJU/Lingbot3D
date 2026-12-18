
"""Compact, aligned spatial contact supervision from verified simulator replay."""
import json
from pathlib import Path
import os
import tempfile

import numpy as np

MAX_TRIANGLES = 64


def save_spatial(output, labels, raw_path, collider_path):
    with np.load(raw_path, allow_pickle=False) as raw:
        if raw["episode_source_sha256"].item() != labels["episode_source_sha256"].item():
            raise ValueError("Source hash mismatch")
        idx = labels["raw_frame_index"]
        take = idx.clip(min=0)
        points = raw["contact_point_world_m"][take].copy()
        poses = raw["finger_to_world"][take].copy()
        fingers = raw["finger_links"].tolist()
        point_valid = np.isfinite(points).all(axis=-1) & (idx[:, None] >= 0)
    points[~point_valid] = 0
    if not np.isfinite(poses).all():
        raise ValueError("Nonfinite finger pose")
    colliders = json.loads(Path(collider_path).read_text())
    triangles = np.zeros((2, 2, MAX_TRIANGLES, 3, 3), dtype=np.float32)
    triangle_valid = np.zeros((2, 2, MAX_TRIANGLES), dtype=bool)
    for h, names in enumerate(fingers):
        for f, name in enumerate(names):
            c = colliders[name]
            xyz = np.asarray(c["vertices_shape"]) * np.asarray(c["scale"])
            pose = np.asarray(c["shape_to_finger"])
            xyz = xyz @ pose[:3, :3].T + pose[:3, 3]
            mesh = xyz[np.asarray(c["triangles"], dtype=int)]
            if len(mesh) > MAX_TRIANGLES or not np.isfinite(mesh).all():
                raise ValueError("Unsupported finger mesh")
            # Orient the faces outward using an interior point of the convex mesh.
            normal = np.cross(mesh[:, 1] - mesh[:, 0], mesh[:, 2] - mesh[:, 0])
            flip = np.sum(normal * (xyz.mean(axis=0) - mesh[:, 0]), axis=-1) > 0
            mesh[flip] = mesh[flip][:, [0, 2, 1]]
            triangles[h, f, :len(mesh)] = mesh
            triangle_valid[h, f, :len(mesh)] = True
    arrays = dict(
        coordinate="lerobot", format="base4.spatial.v1", episode_index=labels["episode_index"],
        episode_source_sha256=labels["episode_source_sha256"], hands=labels["hands"],
        raw_frame_index=idx, contact_point_world_m=points, point_valid=point_valid,
        finger_to_world=poses, finger_triangles_m=triangles, triangle_valid=triangle_valid,
        contact_event=labels["contact_event"], event_valid=labels["event_valid"],
        pre_contact_geometry_valid=labels["pre_contact_geometry_valid"] & point_valid,
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as file:
        tmp = Path(file.name)
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)
