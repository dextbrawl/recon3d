"""Reconstructs prepared Objectron sequences and evaluates them against ARKit (ADR-0018).

For each sequence folder written by fetch_objectron.py:

1. Ingestion without a mask (real, cluttered background; the crop happens in 3D).
2. Full pipeline: incremental SfM + Bundle Adjustment + outlier removal.
3. Sim(3) alignment of the registered camera centres onto the ARKit ones (Umeyama),
   then ATE (metres) and rotation error (degrees), as in ADR-0007.
4. Crop of the aligned cloud with the annotated 3D boxes of the object.

Writes, per sequence, in <output>/<sequence>/:
- reconstruction.ply / .npz / metadata.json: the raw pipeline output (whole scene).
- object.ply: the object only, aligned to the metric ARKit world.
- cameras.npz: estimated (aligned) and ground-truth camera centres, and the boxes.
- metrics.json.
And <output>/results.md with one row per sequence, failures included.

Usage:
    uv run python scripts/reconstruct_objectron.py data/objectron/shoe-batch-1-1
    uv run python scripts/reconstruct_objectron.py data/objectron/* --stride 4
"""

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from reconstruct_video import load_keyframes

from recon3d.calibrate import load_calibration
from recon3d.eval import absolute_trajectory_error, apply_sim3_to_pose, rotation_error_deg
from recon3d.export import write_ply
from recon3d.objectron import arkit_to_opencv, parse_sequence, points_in_box, to_portrait
from recon3d.reconstruct import ReconstructionConfig, reconstruct
from recon3d.sfm import ReconstructionResult

BOX_MARGIN = 0.15  # the annotated boxes are tight; keep points slightly outside them


@dataclass
class SequenceMetrics:
    sequence: str
    keyframes: int = 0
    registered: int = 0
    points_scene: int = 0
    points_object: int = 0
    ba_rmse_px: float | None = None
    ate_rmse_m: float | None = None
    rot_err_mean_deg: float | None = None
    rot_err_max_deg: float | None = None
    seconds: float = 0.0
    error: str | None = None


def ground_truth_poses(annotation: Path):
    """Portrait OpenCV world-to-camera poses by frame index, and the object boxes."""
    sequence = parse_sequence(annotation.read_bytes())
    poses = {
        f.frame_id: to_portrait(f.intrinsics, arkit_to_opencv(f.transform), f.height)[1]
        for f in sequence.frames
    }
    return poses, sequence.boxes


def run_sequence(folder: Path, output_root: Path, args) -> SequenceMetrics:
    metrics = SequenceMetrics(sequence=folder.name)
    out = output_root / folder.name
    start = time.perf_counter()
    try:
        calibration = load_calibration(folder / "calibration.json")
        _, _, keyframes = load_keyframes(
            folder / "video.mp4",
            calibration,
            stride=args.stride,
            max_frames=args.max_frames,
            blur_threshold=args.blur_threshold,
            min_flow=args.min_flow,
        )
        metrics.keyframes = len(keyframes)
        output = reconstruct(keyframes, out, ReconstructionConfig())
    except Exception as exc:  # report every failure in the table, keep going
        metrics.error = f"{type(exc).__name__}: {exc}"
        metrics.seconds = time.perf_counter() - start
        return metrics

    result = output.result
    metrics.registered = len(output.registered)
    metrics.points_scene = len(result.points)
    metrics.ba_rmse_px = output.ba_report.final_rmse

    gt_by_frame, boxes = ground_truth_poses(folder / "annotation.pbdata")
    gt = [gt_by_frame[i] for i in output.registered]
    if len(gt) < 3:  # Sim(3) needs at least 3 camera centres
        metrics.error = f"only {len(gt)} views registered, cannot align to ground truth"
        metrics.seconds = time.perf_counter() - start
        return metrics
    ate = absolute_trajectory_error(result.poses, gt)
    rot = rotation_error_deg(result.poses, gt, ate.sim3)
    metrics.ate_rmse_m = ate.rmse
    metrics.rot_err_mean_deg = rot.mean
    metrics.rot_err_max_deg = rot.max

    # Move the cloud into the metric ARKit world and keep what falls in the boxes.
    points = ate.sim3.apply(result.points)
    keep = np.zeros(len(points), dtype=bool)
    for box in boxes:
        keep |= points_in_box(points, box, margin=BOX_MARGIN)
    metrics.points_object = int(keep.sum())
    aligned_poses = [apply_sim3_to_pose(p, ate.sim3) for p in result.poses]
    obj = ReconstructionResult(
        points=points[keep],
        errors=result.errors[keep],
        poses=aligned_poses,
        colors=None if result.colors is None else result.colors[keep],
    )
    if metrics.points_object > 0:
        write_ply(obj, out / "object.ply")
    np.savez(
        out / "cameras.npz",
        frames=np.array(output.registered),
        centres_est=np.array([p.optical_center for p in aligned_poses]),
        centres_gt=np.array([p.optical_center for p in gt]),
        rotations_est=np.array([p.R for p in aligned_poses]),
        all_centres_gt=np.array([gt_by_frame[i].optical_center for i in sorted(gt_by_frame)]),
        box_rotations=np.array([b.rotation for b in boxes]),
        box_translations=np.array([b.translation for b in boxes]),
        box_scales=np.array([b.scale for b in boxes]),
    )
    metrics.seconds = time.perf_counter() - start
    (out / "metrics.json").write_text(json.dumps(asdict(metrics), indent=2) + "\n")
    return metrics


def _fmt(value, spec: str) -> str:
    return "–" if value is None else format(value, spec)


def markdown_table(rows: list[SequenceMetrics]) -> str:
    lines = [
        "| Sequence | Registered views | Object points | BA RMSE (px) "
        "| ATE (cm) | Rotation error mean / max (°) | Time (s) | Notes |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        pct = f" ({100 * r.registered / r.keyframes:.0f} %)" if r.keyframes else ""
        ate_cm = None if r.ate_rmse_m is None else 100 * r.ate_rmse_m
        rot = (
            "–"
            if r.rot_err_mean_deg is None
            else f"{r.rot_err_mean_deg:.2f} / {r.rot_err_max_deg:.2f}"
        )
        lines.append(
            f"| {r.sequence} | {r.registered}/{r.keyframes}{pct} | {r.points_object} "
            f"| {_fmt(r.ba_rmse_px, '.2f')} | {_fmt(ate_cm, '.2f')} | {rot} "
            f"| {r.seconds:.0f} | {r.error or ''} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("folders", nargs="+", type=Path, help="Folders from fetch_objectron.py")
    parser.add_argument("--output", type=Path, default=Path("output/objectron"))
    parser.add_argument("--stride", type=int, default=3, help="Use 1 out of every N frames")
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--blur-threshold", type=float, default=20.0)
    parser.add_argument("--min-flow", type=float, default=15.0, help="Minimum parallax (px)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    rows = []
    for folder in args.folders:
        print(f"=== {folder.name}")
        rows.append(run_sequence(folder, args.output, args))
        print(markdown_table(rows[-1:]))
    table = markdown_table(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.md").write_text(table)
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
