"""Reconstructs a real object video into a point cloud: the full multi-view pipeline.

Steps: ingestion (undistort + mask + blur filter + keyframes, same flags as
ingest_video.py) -> masked SIFT -> incremental SfM -> Bundle Adjustment -> outlier
removal -> reconstruction.ply / reconstruction.npz / metadata.json in --output.

Usage:
    uv run python scripts/reconstruct_video.py data/objeto.mp4 --hsv-bg 35,60,40:85,255,255
    uv run python scripts/reconstruct_video.py data/objeto.mp4 --grabcut 400,200,900,700
    uv run python scripts/reconstruct_video.py data/objeto.mp4 --stride 3 --view

Tip: first run ingest_video.py and check the masks; use the same flags here.
"""

import argparse
import logging
import sys
from pathlib import Path

from ingest_video import parse_hsv_range, parse_ints

from recon3d.calibrate import CalibrationResult, load_calibration
from recon3d.ingest import (
    DEFAULT_BLUR_THRESHOLD,
    Keyframe,
    ResolutionMismatchError,
    filter_blurry_frames,
    ingest_video,
    segment_grabcut,
    segment_hsv,
    select_keyframes,
)
from recon3d.reconstruct import ReconstructionConfig, reconstruct
from recon3d.sfm import InsufficientMatchesError


def load_keyframes(
    video: Path,
    calibration: CalibrationResult,
    hsv_bg: tuple[tuple[int, int, int], tuple[int, int, int]] | None = None,
    grabcut: tuple[int, int, int, int] | None = None,
    stride: int = 5,
    max_frames: int = 150,
    blur_threshold: float = DEFAULT_BLUR_THRESHOLD,
    min_flow: float = 5.0,
) -> tuple[list[Keyframe], list[Keyframe], list[Keyframe]]:
    """Ingestion: undistort + mask, drop blurry frames, pick keyframes.

    Returns (frames read, sharp frames, keyframes). Shared with benchmark_videos.py.
    """
    segment = None
    if hsv_bg:
        lower, upper = hsv_bg

        def segment(image):
            return segment_hsv(image, lower, upper)

    elif grabcut:

        def segment(image):
            return segment_grabcut(image, grabcut)

    frames = ingest_video(video, calibration, segment=segment, stride=stride, max_frames=max_frames)
    # Sharpness and flow are measured on the object only (ADR-0010 amendment).
    kept = filter_blurry_frames(
        [f.image for f in frames], blur_threshold, masks=[f.mask for f in frames]
    )
    sharp = [frames[i] for i in kept]
    picked = select_keyframes(
        [f.image for f in sharp],
        min_displacement=min_flow,
        K=calibration.K,
        masks=[f.mask for f in sharp],
    )
    return frames, sharp, [sharp[i] for i in picked]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("video", type=Path, help="Orbital video of the object")
    parser.add_argument("--calibration", type=Path, default=Path("data/calibration.json"))
    seg = parser.add_mutually_exclusive_group()
    seg.add_argument("--hsv-bg", type=parse_hsv_range, help="BACKGROUND HSV range (see ingest)")
    seg.add_argument("--grabcut", type=lambda t: parse_ints(t, 4), help="Box x,y,width,height")
    parser.add_argument("--stride", type=int, default=5, help="Use 1 out of every N frames")
    parser.add_argument("--max-frames", type=int, default=150)
    parser.add_argument("--blur-threshold", type=float, default=DEFAULT_BLUR_THRESHOLD)
    parser.add_argument("--min-flow", type=float, default=5.0, help="Minimum parallax (px)")
    parser.add_argument("--ratio", type=float, default=0.75, help="Lowe ratio")
    parser.add_argument("--output", type=Path, default=Path("output/reconstruction"))
    parser.add_argument("--view", action="store_true", help="Open the cloud in Open3D at the end")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if not args.calibration.is_file():
        print(f"ERROR: {args.calibration} does not exist. Calibrate first (see README).")
        return 1
    calibration = load_calibration(args.calibration)

    try:
        frames, sharp, keyframes = load_keyframes(
            args.video,
            calibration,
            hsv_bg=args.hsv_bg,
            grabcut=args.grabcut,
            stride=args.stride,
            max_frames=args.max_frames,
            blur_threshold=args.blur_threshold,
            min_flow=args.min_flow,
        )
    except (ResolutionMismatchError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1
    print(f"Frames: {len(frames)} read, {len(sharp)} sharp, {len(keyframes)} keyframes.")

    try:
        output = reconstruct(keyframes, args.output, ReconstructionConfig(ratio=args.ratio))
    except (InsufficientMatchesError, ValueError, RuntimeError) as exc:
        print(f"ERROR in the reconstruction: {exc}")
        print("Hints: more texture on the object, a larger object in the frame, a better mask.")
        return 1

    result, report = output.result, output.ba_report
    print(f"Registered views:  {len(output.registered)} of {len(keyframes)}")
    print(f"Final points:      {len(result.points)}")
    print(f"Reprojection (BA): RMSE {report.initial_rmse:.3f} -> {report.final_rmse:.3f} px")
    for path in output.files.values():
        print(f"Exported:          {path}")

    if args.view:
        import open3d as o3d

        cloud = o3d.io.read_point_cloud(str(output.files["reconstruction.ply"]))
        o3d.visualization.draw_geometries([cloud], window_name="recon3d - reconstruction")
    return 0


if __name__ == "__main__":
    sys.exit(main())
