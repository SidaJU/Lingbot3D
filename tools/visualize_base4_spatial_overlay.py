"""Overlay numeric Base4 contact maps and replay contact points on RGB."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lingbotvla.utils.spatial_visualization import plot_overlays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", type=Path, required=True)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", default="Base4 spatial contact field")
    args = parser.parse_args()
    with np.load(args.maps, allow_pickle=False) as file:
        arrays = {key: file[key] for key in file.files}
    with Image.open(args.rgb) as image:
        report = plot_overlays(args.output, image.convert("RGB"), arrays, args.title)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
