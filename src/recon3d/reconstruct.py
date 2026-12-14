"""Multi-view reconstruction pipeline: keyframes in, point cloud files out (ADR-0013).

Stages:
1. Features: SIFT restricted to each keyframe's foreground mask, with colors sampled at
   every keypoint.
2. Incremental SfM: two-view initialization, PnP registration and track triangulation
   (ADR-0012).
3. Bundle Adjustment: joint refinement of poses and points (sparse Jacobian, Huber).
4. Statistical outlier removal (after BA, once).
5. Export: reconstruction.ply, reconstruction.npz and metadata.json.

Ingestion (video, undistortion, segmentation, keyframe selection) happens before, in
`recon3d.ingest`, so this module can be tested with rendered keyframes.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from recon3d.export import write_metadata, write_npz, write_ply
from recon3d.filter import remove_statistical_outliers
from recon3d.ingest.video import Keyframe
from recon3d.sfm import (
    BundleAdjustmentReport,
    ReconstructionResult,
    ViewFeatures,
    bundle_adjust,
    extract_features,
    reconstruct_incremental,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReconstructionConfig:
    """Tunable parameters of every stage (defaults match each module's own)."""

    ratio: float = 0.75  # Lowe ratio test
    ransac_threshold: float = 1.0  # epipolar threshold of the initial pair (px)
    pnp_threshold: float = 2.0  # PnP RANSAC threshold (px)
    max_reprojection_error: float = 2.0  # to keep a newly triangulated point (px)
    min_pnp_inliers: int = 15  # to accept a view as registered
    window_size: int = 5  # registration window M: registered views matched per new view
    init_max_offset: int = 10  # initial pair (0, j) searched for j in 1..init_max_offset
    init_max_homography_ratio: float = 0.8  # inliers(H) / inliers(E) of the initial pair
    init_min_angle_deg: float = 2.0  # median triangulation angle of the initial pair
    init_min_points: int = 100  # valid triangulated points of the initial pair
    ba_loss: str = "huber"
    ba_f_scale: float = 2.0  # px
    ba_ftol: float = 1e-5  # BA stopping tolerance (ADR-0017)
    ba_max_nfev: int | None = 200  # BA evaluations cap per stage (ADR-0017)
    sor_k: int = 20
    sor_alpha: float = 2.0


@dataclass(frozen=True)
class PipelineOutput:
    """Everything the pipeline produced.

    Attributes:
        result: final (BA-refined, SOR-filtered) reconstruction.
        registered: `Keyframe.index` of each registered view, in pose order.
        ba_report: Bundle Adjustment summary.
        files: written artifacts by name ('reconstruction.ply', ...).
    """

    result: ReconstructionResult
    registered: list[int]
    ba_report: BundleAdjustmentReport
    files: dict[str, Path] = field(default_factory=dict)


def keyframe_features(keyframe: Keyframe) -> ViewFeatures:
    """SIFT inside the mask, plus the RGB color of the pixel under each keypoint."""
    keypoints, descriptors = extract_features(keyframe.image, keyframe.mask)
    h, w = keyframe.image.shape[:2]
    cols = np.clip(np.round(keypoints[:, 0]).astype(int), 0, w - 1)
    rows = np.clip(np.round(keypoints[:, 1]).astype(int), 0, h - 1)
    colors = keyframe.image[rows, cols][:, ::-1]  # OpenCV images are BGR; exports are RGB
    return ViewFeatures(keypoints=keypoints, descriptors=descriptors, colors=colors)


def reconstruct(
    keyframes: list[Keyframe],
    output_dir: str | Path,
    config: ReconstructionConfig | None = None,
) -> PipelineOutput:
    """Runs the full multi-view pipeline and writes the three artifacts.

    Args:
        keyframes: undistorted, masked keyframes in temporal order (all with the same K).
        output_dir: directory for reconstruction.ply / .npz and metadata.json (created).
        config: stage parameters; defaults if None.

    Returns:
        PipelineOutput with the final reconstruction and the written paths.

    Raises:
        ValueError: if fewer than 2 keyframes are given.
        InsufficientMatchesError: if the initial pair cannot be matched (e.g. textureless
            object or empty masks). Nothing is written in that case.
    """
    config = config or ReconstructionConfig()
    if len(keyframes) < 2:
        raise ValueError(f"At least 2 keyframes are required, got {len(keyframes)}")
    K = np.asarray(keyframes[0].K, dtype=np.float64)

    views = [keyframe_features(kf) for kf in keyframes]
    logger.info("Features: %s keypoints per keyframe", [len(v.keypoints) for v in views])

    raw, registered_pos = reconstruct_incremental(
        views,
        K,
        ratio=config.ratio,
        ransac_threshold=config.ransac_threshold,
        pnp_threshold=config.pnp_threshold,
        max_reprojection_error=config.max_reprojection_error,
        min_pnp_inliers=config.min_pnp_inliers,
        window_size=config.window_size,
        init_max_offset=config.init_max_offset,
        init_max_homography_ratio=config.init_max_homography_ratio,
        init_min_angle_deg=config.init_min_angle_deg,
        init_min_points=config.init_min_points,
    )
    registered = [keyframes[i].index for i in registered_pos]
    logger.info(
        "Incremental SfM: %d/%d views registered, %d points",
        len(registered),
        len(keyframes),
        len(raw.points),
    )

    refined, ba_report = bundle_adjust(
        raw,
        K,
        loss=config.ba_loss,
        f_scale=config.ba_f_scale,
        ftol=config.ba_ftol,
        max_nfev=config.ba_max_nfev,
    )
    logger.info(
        "Bundle Adjustment: RMSE %.3f -> %.3f px (%d evaluations)",
        ba_report.initial_rmse,
        ba_report.final_rmse,
        ba_report.num_iterations,
    )

    result = remove_statistical_outliers(refined, k=config.sor_k, alpha=config.sor_alpha)
    logger.info("Outlier removal: %d -> %d points", len(refined.points), len(result.points))

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "reconstruction.ply": write_ply(result, out / "reconstruction.ply"),
        "reconstruction.npz": write_npz(result, out / "reconstruction.npz"),
        "metadata.json": write_metadata(result, out / "metadata.json"),
    }
    logger.info("Exported to %s", out)
    return PipelineOutput(result=result, registered=registered, ba_report=ba_report, files=files)
