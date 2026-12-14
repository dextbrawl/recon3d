"""Downloads Objectron sequences and prepares them as pipeline inputs (ADR-0018).

For each sequence id (as listed in the Objectron index, e.g. `shoe/batch-1/1`) it writes
`data/objectron/<class>-<batch>-<j>/`:

- `video.MOV`: the original phone video (stored landscape, displayed portrait).
- `annotation.pbdata`: ARKit cameras for every frame + the object's 3D boxes.
- `video.mp4`: the video decoded upright and downscaled by `--scale` (ffmpeg), so every
  frame keeps its index.
- `calibration.json`: the median ARKit K, rotated to portrait and scaled, with D = 0.

Usage:
    uv run python scripts/fetch_objectron.py shoe/batch-1/1 cereal_box/batch-2/5
    uv run python scripts/fetch_objectron.py shoe/batch-1/1 --scale 0.5

Sequence ids per class: https://github.com/google-research-datasets/Objectron/tree/master/index
Objectron is released under the Computational Use of Data Agreement (C-UDA); the data
stays under data/ and out of git.
"""

import argparse
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np

from recon3d.calibrate import CalibrationResult, save_calibration
from recon3d.objectron import (
    arkit_to_opencv,
    median_intrinsics,
    parse_sequence,
    scale_intrinsics,
    to_portrait,
)

BUCKET = "https://storage.googleapis.com/objectron"


def sequence_dir(root: Path, sequence_id: str) -> Path:
    """`shoe/batch-1/1` -> root/shoe-batch-1-1."""
    return root / sequence_id.strip("/").replace("/", "-")


def download(url: str, path: Path) -> None:
    if path.is_file():
        print(f"  already there: {path.name}")
        return
    print(f"  downloading {url}")
    tmp = path.with_suffix(path.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(path)


def prepare(sequence_id: str, root: Path, scale: float) -> Path:
    category, batch, number = sequence_id.strip("/").split("/")
    out = sequence_dir(root, sequence_id)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{sequence_id} -> {out}")

    download(f"{BUCKET}/videos/{category}/{batch}/{number}/video.MOV", out / "video.MOV")
    download(f"{BUCKET}/annotations/{category}/{batch}/{number}.pbdata", out / "annotation.pbdata")

    sequence = parse_sequence((out / "annotation.pbdata").read_bytes())
    first = sequence.frames[0]
    # Portrait size after the display rotation, then downscaled (even sizes for H.264).
    width = int(round(first.height * scale / 2)) * 2
    height = int(round(first.width * scale / 2)) * 2

    video = out / "video.mp4"
    if not video.is_file():
        print(f"  ffmpeg: upright + {width}x{height}")
        subprocess.run(
            [
                "ffmpeg", "-loglevel", "error", "-y", "-i", str(out / "video.MOV"),
                "-vf", f"scale={width}:{height}", "-an", "-c:v", "libx264", "-crf", "16",
                "-fps_mode", "passthrough", str(video),
            ],
            check=True,
        )  # fmt: skip

    # One fixed K: median of the per-frame intrinsics, in the portrait frame, rescaled.
    portrait_Ks = [
        to_portrait(f.intrinsics, arkit_to_opencv(f.transform), f.height)[0]
        for f in sequence.frames
    ]
    K = scale_intrinsics(median_intrinsics(portrait_Ks), width / first.height)
    calibration = CalibrationResult(
        K=K,
        D=np.zeros(5),
        rmse=0.0,
        num_views_used=len(sequence.frames),
        image_size=(width, height),
    )
    save_calibration(calibration, out / "calibration.json")
    print(f"  {len(sequence.frames)} cameras, {len(sequence.boxes)} boxes, fx = {K[0, 0]:.1f} px")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("sequences", nargs="+", help="Objectron ids, e.g. shoe/batch-1/1")
    parser.add_argument("--root", type=Path, default=Path("data/objectron"))
    parser.add_argument(
        "--scale", type=float, default=0.5, help="Downscale factor of the video (default 0.5)"
    )
    args = parser.parse_args()
    for sequence_id in args.sequences:
        prepare(sequence_id, args.root, args.scale)
    return 0


if __name__ == "__main__":
    sys.exit(main())
