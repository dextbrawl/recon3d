import numpy as np
import pytest

from recon3d.benchmark import BenchmarkRow, markdown_table, orbit_angle_deg, summarize_run
from recon3d.reconstruct import PipelineOutput
from recon3d.sfm import BundleAdjustmentReport, CameraPose, ReconstructionResult


def _rot_y(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]])


def _orbit_poses(num: int, step_deg: float) -> list[CameraPose]:
    """Cameras on a circle around the origin, each one step_deg further than the previous."""
    poses = []
    for i in range(num):
        R = _rot_y(i * step_deg)
        poses.append(CameraPose(R=R, t=np.array([0.0, 0.0, 3.0])))
    return poses


def test_orbit_angle_sums_relative_rotations():
    assert orbit_angle_deg(_orbit_poses(10, 15.0)) == pytest.approx(135.0, abs=1e-9)


def test_orbit_angle_ignores_translation_and_handles_single_pose():
    poses = _orbit_poses(3, 20.0)
    moved = [CameraPose(R=p.R, t=p.t + np.array([5.0, -1.0, 2.0])) for p in poses]
    assert orbit_angle_deg(moved) == pytest.approx(40.0, abs=1e-9)
    assert orbit_angle_deg(poses[:1]) == 0.0


def test_orbit_angle_accumulates_beyond_180_degrees():
    # 25 steps of 10 deg go 240 deg around: a sum, not the angle between first and last.
    assert orbit_angle_deg(_orbit_poses(25, 10.0)) == pytest.approx(240.0, abs=1e-9)


def _pipeline_output(num_views: int, num_points: int) -> PipelineOutput:
    result = ReconstructionResult(
        points=np.zeros((num_points, 3)),
        errors=np.zeros(num_points),
        poses=_orbit_poses(num_views, 15.0),
    )
    report = BundleAdjustmentReport(
        initial_cost=10.0,
        final_cost=1.0,
        initial_rmse=1.2,
        final_rmse=0.27,
        num_iterations=10,
        success=True,
    )
    return PipelineOutput(result=result, registered=list(range(num_views)), ba_report=report)


def test_summarize_run_builds_a_row_from_pipeline_output():
    row = summarize_run(
        "libro",
        _pipeline_output(num_views=8, num_points=4518),
        frames_read=150,
        frames_sharp=120,
        num_keyframes=10,
        seconds=42.0,
    )

    assert row == BenchmarkRow(
        name="libro",
        frames_read=150,
        frames_sharp=120,
        num_keyframes=10,
        registered=8,
        points=4518,
        ba_rmse=0.27,
        orbit_deg=pytest.approx(105.0),
        seconds=42.0,
    )
    assert row.registered_pct == pytest.approx(80.0)


def test_failed_run_has_no_reconstruction_metrics():
    row = summarize_run(
        "vacío",
        None,
        frames_read=10,
        frames_sharp=0,
        num_keyframes=0,
        seconds=1.0,
        error="sin fotogramas",
    )
    assert row.registered == 0 and row.points == 0
    assert row.ba_rmse is None and row.orbit_deg is None
    assert row.registered_pct == 0.0


def test_markdown_table_has_header_and_one_line_per_row():
    ok = summarize_run(
        "libro",
        _pipeline_output(8, 4518),
        frames_read=150,
        frames_sharp=120,
        num_keyframes=10,
        seconds=42.0,
    )
    failed = summarize_run(
        "vacío",
        None,
        frames_read=10,
        frames_sharp=0,
        num_keyframes=0,
        seconds=1.0,
        error="sin fotogramas",
    )

    lines = markdown_table([ok, failed]).strip().splitlines()

    assert len(lines) == 4  # header, separator, two rows
    assert lines[0].startswith("| Vídeo |")
    assert set(lines[1].replace("|", "").strip()) <= {"-", ":", " "}
    assert "| libro | 150 / 120 / 10 | 8 (80 %) | 4518 | 0.27 | 105 |" in lines[2]
    assert "vacío" in lines[3] and "sin fotogramas" in lines[3]
