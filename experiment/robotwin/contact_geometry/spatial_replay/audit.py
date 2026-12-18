"""Audit spatial replay labels against the ten training datasets and camera mapping."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from progress import DATA, RUN, ROOT, progress


def audit():
    report = progress()
    mapping_root = ROOT.parent / "Lingbot3D_3dbase2/data/trajectory_aligned_cameras"
    camera_root = ROOT / "data/camera_sidecars"
    errors = []
    frames = events = positives = geometry_frames = unobserved = 0
    for dataset in report["datasets"]:
        name = dataset["dataset"]
        mapping = {int(r["episode_index"]): r for r in json.loads((mapping_root / name / "episodes.json").read_text())}
        for path in sorted((DATA/name).glob("episode_*.spatial.npz")):
            try:
                episode = int(path.name.split("_")[1].split(".")[0])
                m = np.array([-1 if x is None else x for x in mapping[episode]["source_frame_indices"]])
                t = len(m)
                with np.load(path,allow_pickle=False) as s:
                    assert s["format"].item()=="base4.spatial.v1" and s["coordinate"].item()=="lerobot"
                    assert s["episode_index"].item()==episode and s["hands"].tolist()==["left","right"]
                    raw = s["raw_frame_index"]
                    assert raw.shape == (t,) and np.array_equal(m[raw>=0],raw[raw>=0])
                    assert s["contact_point_world_m"].shape==(t,2,3) and s["finger_to_world"].shape==(t,2,2,4,4)
                    assert s["finger_triangles_m"].shape==(2,2,64,3,3) and s["triangle_valid"].shape==(2,2,64)
                    assert s["triangle_valid"].any(-1).all()
                    for key in ("contact_point_world_m","finger_to_world","finger_triangles_m"):
                        assert np.isfinite(s[key]).all()
                    event, valid, geom, point = (s[key] for key in ("contact_event","event_valid","pre_contact_geometry_valid","point_valid"))
                    assert all(x.shape==(t,2) for x in (event,valid,geom,point))
                    assert not (event & ~valid).any() and not (geom & ~point).any()
                    assert not (valid[raw<0].any() or geom[raw<0].any())
                    with np.load(camera_root/name/f"episode_{episode:06d}.camera.npz",allow_pickle=False) as c:
                        cam_map=np.array(json.loads(c["__meta_json__"].item())["source_frame_indices"])
                        assert cam_map.shape==(t,) and np.array_equal(cam_map[raw>=0],raw[raw>=0])
                    frames+=t
                    has_contact = bool(point.any())
                    unobserved += int(not has_contact)
                    events+=int((valid & has_contact).sum()); positives+=int((event & valid & has_contact).sum()); geometry_frames+=int(geom.sum())
            except Exception as exc:
                errors.append({"file":str(path),"error":repr(exc)})
    report.update({"frames":frames,"valid_hand_events":events,"positive_hand_events":positives,
                   "valid_hand_geometry_frames":geometry_frames,"episodes_without_qualified_contact":unobserved,"invalid_files":errors})
    tmp = RUN/f"audit.{os.getpid()}.json.tmp"
    tmp.write_text(json.dumps(report,indent=2)+"\n")
    tmp.replace(RUN/"audit.json")
    print(f"Audit: {report['available']} files, {frames} frames, {len(errors)} invalid files, "
          f"{positives} positive hand-events, {geometry_frames} valid hand-geometry frames",flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--after-completion",action="store_true")
    args=p.parse_args()
    if args.after_completion:
        while not (RUN/"completed.json").is_file():
            time.sleep(60)
    result=audit()
    if result["invalid_files"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
