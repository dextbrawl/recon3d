"""Renders a turntable GIF of a reconstruction from reconstruct_objectron.py (ADR-0018).

Offscreen Open3D render of `object.ply`, swinging around the gravity axis (+y in the
ARKit world) on the side the cameras filmed, assembled into a GIF with ffmpeg.
With --trajectories the view zooms out and also draws the estimated camera centres
(orange) over the ARKit trajectory (grey); --frames 1 writes a single PNG.

Usage:
    uv run python scripts/render_turntable.py output/objectron/book-batch-20-35
    uv run python scripts/render_turntable.py output/objectron/book-batch-20-35 \
        --trajectories --frames 1 --elevation 3
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

ESTIMATED = [0.93, 0.45, 0.13]  # orange
GROUND_TRUTH = [0.55, 0.55, 0.55]  # grey


def polyline(points: np.ndarray, color) -> o3d.geometry.LineSet:
    lines = o3d.geometry.LineSet()
    lines.points = o3d.utility.Vector3dVector(points)
    lines.lines = o3d.utility.Vector2iVector([[i, i + 1] for i in range(len(points) - 1)])
    lines.colors = o3d.utility.Vector3dVector([color] * (len(points) - 1))
    return lines


def camera_markers(points: np.ndarray, color, radius: float) -> o3d.geometry.TriangleMesh:
    mesh = o3d.geometry.TriangleMesh()
    for p in points:
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius, resolution=8)
        mesh += sphere.translate(p)
    mesh.paint_uniform_color(color)
    return mesh


def render(folder: Path, out: Path, args) -> None:
    cloud = o3d.io.read_point_cloud(str(folder / "object.ply"))
    cameras = np.load(folder / "cameras.npz")
    centre = np.median(np.asarray(cloud.points), axis=0)
    extent = np.percentile(np.linalg.norm(np.asarray(cloud.points) - centre, axis=1), 95)

    renderer = o3d.visualization.rendering.OffscreenRenderer(args.size, args.size)
    scene = renderer.scene
    scene.set_background([1.0, 1.0, 1.0, 1.0])
    # Linear tone mapping: show the point colours as sampled, not washed out.
    rendering = o3d.visualization.rendering
    scene.view.set_color_grading(
        rendering.ColorGrading(
            rendering.ColorGrading.Quality.HIGH, rendering.ColorGrading.ToneMapping.LINEAR
        )
    )
    points_mat = o3d.visualization.rendering.MaterialRecord()
    points_mat.shader = "defaultUnlit"
    points_mat.point_size = args.point_size
    scene.add_geometry("cloud", cloud, points_mat)

    distance = 3.6 * extent
    if args.trajectories:
        line_mat = o3d.visualization.rendering.MaterialRecord()
        line_mat.shader = "unlitLine"
        line_mat.line_width = 3.0
        mesh_mat = o3d.visualization.rendering.MaterialRecord()
        mesh_mat.shader = "defaultUnlit"
        gt_all, est = cameras["all_centres_gt"], cameras["centres_est"]
        scene.add_geometry("gt", polyline(gt_all, GROUND_TRUTH), line_mat)
        scene.add_geometry("est", camera_markers(est, ESTIMATED, 0.004), mesh_mat)
        # Frame object and cameras together: aim at the middle of everything drawn.
        everything = np.vstack([gt_all, centre[None]])
        centre = (everything.min(axis=0) + everything.max(axis=0)) / 2
        # A sphere of radius r fits a 35 degree field of view from r / sin(17.5 deg) ~ 3.3 r.
        distance = 3.8 * np.linalg.norm(everything - centre, axis=1).max()

    # Start from the side the cameras actually saw (mean azimuth of the estimated centres).
    seen = cameras["centres_est"].mean(axis=0) - centre
    azimuth = np.arctan2(seen[0], seen[2])

    with tempfile.TemporaryDirectory() as tmp:
        for i in range(args.frames):
            phase = 2 * np.pi * i / args.frames
            if args.sweep >= 360:
                angle = azimuth + phase  # full turn
            else:  # swing back and forth around the filmed side
                angle = azimuth + np.radians(args.sweep) / 2 * np.sin(phase)
            offset = np.array([np.sin(angle), args.elevation, np.cos(angle)])
            eye = centre + distance * offset / np.linalg.norm(offset)
            renderer.setup_camera(35.0, centre, eye, [0.0, 1.0, 0.0])
            image = np.asarray(renderer.render_to_image())
            cv2.imwrite(f"{tmp}/{i:03d}.png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        if args.frames == 1:
            shutil.copy(f"{tmp}/000.png", out.with_suffix(".png"))
            return
        palette = f"{tmp}/palette.png"
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-i", f"{tmp}/%03d.png",
             "-vf", "palettegen=reserve_transparent=0", palette],
            check=True,
        )  # fmt: skip
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(args.fps),
             "-i", f"{tmp}/%03d.png", "-i", palette,
             "-lavfi", "paletteuse=dither=bayer:bayer_scale=4", "-loop", "0", str(out)],
            check=True,
        )  # fmt: skip


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("folder", type=Path, help="Sequence folder in output/objectron")
    parser.add_argument("--output", type=Path, help="GIF path (default: <folder>/turntable.gif)")
    parser.add_argument("--trajectories", action="store_true", help="Also draw the cameras")
    parser.add_argument("--frames", type=int, default=72, help="1 writes a single PNG")
    parser.add_argument("--fps", type=int, default=18)
    parser.add_argument(
        "--sweep", type=float, default=140.0, help="Swing angle in degrees (360 = full turn)"
    )
    parser.add_argument("--size", type=int, default=480, help="Square image side (px)")
    parser.add_argument("--point-size", type=float, default=5.0)
    parser.add_argument("--elevation", type=float, default=0.45, help="Camera height ratio")
    args = parser.parse_args()
    name = "trajectories.gif" if args.trajectories else "turntable.gif"
    out = args.output or args.folder / name
    render(args.folder, out, args)
    print(f"Written: {out if args.frames > 1 else out.with_suffix('.png')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
