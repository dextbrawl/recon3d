"""Visual demo of the pipeline on synthetic data (no camera needed). Two modes:

Two-view (default): virtual object + 2 virtual cameras -> noisy 2D correspondences with
outliers -> two-view reconstruction (MAGSAC++ + triangulation) -> statistical outlier
removal -> export PLY / NPZ / metadata.json -> 3D viewer (Open3D).

Rendered clip (--clip): ray-traced images of a textured sphere or tilted cube -> the full
multi-view pipeline from the images (masked SIFT, incremental SfM, Bundle Adjustment,
outlier removal, export) -> errors against ground truth -> 3D viewer with all cameras.
The rendered keyframes are saved too, so you can see what SIFT sees.

Usage:
    uv run python scripts/demo_synthetic.py
    uv run python scripts/demo_synthetic.py --shape cylinder --points 2000 --noise 1.0
    uv run python scripts/demo_synthetic.py --no-view      # export only, no window
    uv run python scripts/demo_synthetic.py --clip --shape sphere --views 12

Viewer colors: reconstructed points go from blue (low reprojection error) to red (high);
ground-truth points are light gray; camera 0 is green and camera 1 orange.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from recon3d.export import write_metadata, write_npz, write_ply
from recon3d.filter import remove_statistical_outliers
from recon3d.sfm import CameraPose, ReconstructionResult, SyntheticScene, estimate_two_view_geometry


def error_colors(errors: np.ndarray) -> np.ndarray:
    """(N,) reprojection errors -> (N, 3) uint8 colors from blue (low) to red (high)."""
    scale = max(float(np.percentile(errors, 95)), 1e-12)
    t = np.clip(errors / scale, 0.0, 1.0)[:, None]
    blue, red = np.array([40, 90, 255]), np.array([255, 40, 40])
    return ((1.0 - t) * blue + t * red).astype(np.uint8)


def camera_frustum(pose: CameraPose, K: np.ndarray, image_size, color, depth=0.3):
    """Open3D LineSet drawing a camera pyramid at the pose's optical center."""
    import open3d as o3d

    w, h = image_size
    corners_px = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], dtype=np.float64)
    rays_cam = (np.linalg.inv(K) @ corners_px.T).T * depth  # points at Z = depth in camera
    corners_world = (rays_cam - pose.t) @ pose.R  # X_w = R^T (X_c - t)
    vertices = np.vstack([pose.optical_center, corners_world])
    lines = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]]
    frustum = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(vertices), lines=o3d.utility.Vector2iVector(lines)
    )
    frustum.paint_uniform_color(color)
    return frustum


def run_clip(args) -> int:
    """Full multi-view pipeline on a ray-traced clip, compared with ground truth."""
    import cv2

    from recon3d.eval import absolute_trajectory_error, align_poses, rotation_error_deg
    from recon3d.ingest.synthetic_clip import render_synthetic_clip
    from recon3d.reconstruct import reconstruct

    if args.shape not in ("sphere", "cube"):
        print("ERROR: --clip solo admite --shape sphere o cube")
        return 1
    size = 1.0 if args.shape == "sphere" else 0.8
    clip = render_synthetic_clip(shape=args.shape, size=size, num_views=args.views, seed=args.seed)
    frames_dir = args.output / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for kf in clip.keyframes:
        cv2.imwrite(str(frames_dir / f"frame_{kf.index:02d}.png"), kf.image)
    print(f"Clip: {args.shape}, {args.views} vistas renderizadas en {frames_dir}/")

    output = reconstruct(clip.keyframes, args.output)
    result, report = output.result, output.ba_report
    gt = [clip.poses[i] for i in output.registered]
    ate = absolute_trajectory_error(result.poses, gt)
    rot = rotation_error_deg(result.poses, gt, align_poses(result.poses, gt))
    print(f"Vistas registradas: {len(output.registered)} de {args.views}")
    print(f"Puntos finales:     {len(result.points)}")
    print(f"Reproyección (BA):  RMSE {report.initial_rmse:.3f} -> {report.final_rmse:.3f} px")
    print(f"ATE (tras Sim(3)):  {ate.rmse:.4f} (línea base = 1)")
    print(f"Error de rotación:  media {rot.mean:.3f} grados")
    for path in output.files.values():
        print(f"Exportado:          {path}")

    if args.no_view:
        return 0
    import open3d as o3d

    K = clip.keyframes[0].K
    image_size = clip.keyframes[0].image.shape[1::-1]
    cloud = o3d.io.read_point_cloud(str(output.files["reconstruction.ply"]))
    geometries = [cloud] + [
        camera_frustum(pose, K, image_size, [1.0, 0.6, 0.0], depth=0.5) for pose in result.poses
    ]
    print("\nAbriendo visor 3D (ratón: girar/zoom, tecla Q para cerrar)...")
    o3d.visualization.draw_geometries(geometries, window_name="recon3d - clip sintético")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--shape", choices=["sphere", "cube", "cylinder"], default="cube")
    parser.add_argument("--points", type=int, default=1500, help="Number of 3D points")
    parser.add_argument("--noise", type=float, default=0.5, help="Pixel noise std (px)")
    parser.add_argument("--outliers", type=float, default=0.2, help="Fraction of wrong matches")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("output/demo"))
    parser.add_argument("--no-view", action="store_true", help="Skip the 3D viewer window")
    parser.add_argument("--clip", action="store_true", help="Full pipeline on rendered images")
    parser.add_argument("--views", type=int, default=10, help="Rendered views (--clip)")
    args = parser.parse_args()
    if args.clip:
        if args.output == Path("output/demo"):
            args.output = Path("output/demo_clip")
        return run_clip(args)

    image_size = (1280, 720)
    scene = SyntheticScene.create(
        num_cameras=2,
        num_points=args.points,
        shape=args.shape,
        image_size=image_size,
        seed=args.seed,
    )
    pts0, pts1, _ = scene.get_correspondences(
        0, 1, noise_std=args.noise, outlier_ratio=args.outliers, seed=args.seed
    )
    print(
        f"Escena: {args.shape} con {args.points} puntos, ruido {args.noise} px, "
        f"{args.outliers:.0%} de correspondencias erróneas"
    )

    raw = estimate_two_view_geometry(pts0, pts1, scene.K)
    filtered = remove_statistical_outliers(raw)
    result = ReconstructionResult(
        points=filtered.points,
        errors=filtered.errors,
        poses=filtered.poses,
        colors=error_colors(filtered.errors),
    )

    # Same frame and unit baseline as the ground truth, so errors are directly comparable
    gt = scene.poses[1]
    cos_angle = np.clip((np.trace(result.poses[1].R.T @ gt.R) - 1.0) / 2.0, -1.0, 1.0)
    from scipy.spatial import cKDTree

    dist_to_gt, _ = cKDTree(scene.points_3d).query(result.points)
    print(f"Triangulados:      {len(raw.points)} puntos (tras RANSAC y quiralidad)")
    print(f"Tras filtro SOR:   {len(result.points)} puntos")
    print(f"Error de rotación: {np.degrees(np.arccos(cos_angle)):.3f} grados")
    print(f"Error de puntos:   mediana {np.median(dist_to_gt):.4f} (unidades de línea base = 1)")
    print(f"Reproyección:      mediana {np.median(result.errors):.3f} px")

    args.output.mkdir(parents=True, exist_ok=True)
    for path in (
        write_ply(result, args.output / "cloud.ply"),
        write_npz(result, args.output / "cloud.npz"),
        write_metadata(result, args.output / "metadata.json"),
    ):
        print(f"Exportado:         {path}")

    if args.no_view:
        return 0

    import open3d as o3d

    cloud = o3d.io.read_point_cloud(str(args.output / "cloud.ply"))  # re-read: proves the PLY
    ground_truth = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(scene.points_3d))
    ground_truth.paint_uniform_color([0.8, 0.8, 0.8])
    geometries = [
        ground_truth,
        cloud,
        camera_frustum(result.poses[0], scene.K, image_size, [0.1, 0.8, 0.1]),
        camera_frustum(result.poses[1], scene.K, image_size, [1.0, 0.6, 0.0]),
    ]
    print("\nAbriendo visor 3D (ratón: girar/zoom, tecla Q para cerrar)...")
    o3d.visualization.draw_geometries(geometries, window_name="recon3d - demo sintética")
    return 0


if __name__ == "__main__":
    sys.exit(main())
