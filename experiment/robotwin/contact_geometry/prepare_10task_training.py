"""Create a spatial Base4 run from the exact previous ten-dataset run."""
import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-run", type=Path, required=True)
    parser.add_argument("--output-run", type=Path, required=True)
    args = parser.parse_args()
    previous, output = args.previous_run.resolve(), args.output_run.resolve()
    output.mkdir(parents=True, exist_ok=True)
    old_config = previous / "lingbotvla_base4_10task_15k.yaml"
    config = yaml.safe_load(old_config.read_text())
    config["train"]["contact_geometry_spatial"] = True
    config["train"]["output_dir"] = str(output)
    config["data"]["spatial_contact_root"] = str(ROOT / "data/contact_spatial_sidecars")
    config["data"].pop("contact_geometry_root", None)
    if "visual_dir" in config["train"].get("align_params", {}):
        config["train"]["align_params"]["visual_dir"] = str(output / "images")
    config_name = "lingbotvla_base4_spatial_10task_15k.yaml"
    (output / config_name).write_text(yaml.safe_dump(config, sort_keys=False))
    script = (previous / "run_3gpu.sh").read_text()
    script = script.replace(previous.name, output.name).replace(old_config.name, config_name)
    script = script.replace('export LINGBOT_GAUSSIAN_SAVE_INTERVAL=1000',
                            'export LINGBOT_GAUSSIAN_SAVE_INTERVAL="${LINGBOT_GAUSSIAN_SAVE_INTERVAL:-1000}"')
    script = script.replace('mkdir -p "$RUN/logs" "$RUN/gaussian_debug"',
        'mkdir -p "$RUN/logs" "$RUN/gaussian_debug"\n'
        '"$MAIN/envs/Lingbot3D/bin/python" "$WT/experiment/robotwin/contact_geometry/spatial_replay/progress.py"\n'
        'if [[ ! -f "$WT/runs/base4_spatial_data/completed.json" ]]; then\n'
        '  echo "Spatial replay is still running; see runs/base4_spatial_data/progress.json" >&2\n'
        '  exit 1\n'
        'fi\n'
        '"$MAIN/envs/Lingbot3D/bin/python" "$WT/experiment/robotwin/contact_geometry/spatial_replay/audit.py"')
    path = output / "run_3gpu.sh"
    path.write_text(script)
    print(path)


if __name__ == "__main__":
    main()
