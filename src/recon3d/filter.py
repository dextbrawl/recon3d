"""Statistical Outlier Removal (SOR) for sparse 3D reconstructions."""

from scipy.spatial import cKDTree

from recon3d.sfm import ReconstructionResult


def remove_statistical_outliers(
    result: ReconstructionResult, k: int = 20, alpha: float = 2.0
) -> ReconstructionResult:
    """Drops points whose mean k-NN distance exceeds mu + alpha * sigma.

    Neighbours exclude the point itself. If the cloud has fewer than k + 1 points,
    the statistic is undefined and the result is returned unchanged.

    Raises:
        ValueError: if k < 1 or alpha <= 0.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if alpha <= 0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    points = result.points
    if len(points) < k + 1:
        return result
    tree = cKDTree(points)
    distances, _ = tree.query(points, k=k + 1)
    mean_dist = distances[:, 1:].mean(axis=1)
    keep = mean_dist <= mean_dist.mean() + alpha * mean_dist.std()
    return ReconstructionResult(
        points=points[keep],
        errors=result.errors[keep],
        poses=result.poses,
        colors=None if result.colors is None else result.colors[keep],
        observations=(
            None if result.observations is None else result.observations.select_points(keep)
        ),
    )
