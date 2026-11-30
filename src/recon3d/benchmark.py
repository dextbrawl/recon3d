"""Benchmark summary of a pipeline run: one row of metrics per video (ticket #23).

The real-video benchmark itself (`scripts/benchmark_videos.py`) is run by hand and is not
part of pytest; this module holds the pure, testable part: turning a `PipelineOutput` plus
the ingestion counts into a row, and rows into a Markdown table.
"""

from dataclasses import dataclass

from recon3d.eval import rotation_angle_deg
from recon3d.reconstruct import PipelineOutput
from recon3d.sfm import CameraPose


def orbit_angle_deg(poses: list[CameraPose]) -> float:
    """Total rotation travelled along the trajectory, in degrees.

    Sum of the relative rotation angles between consecutive poses (R_{i+1} R_i^T), so a
    full turn adds up to ~360 deg instead of wrapping back to 0 like the angle between the
    first and last camera would.
    """
    return float(
        sum(rotation_angle_deg(b.R @ a.R.T) for a, b in zip(poses, poses[1:], strict=False))
    )


@dataclass(frozen=True)
class BenchmarkRow:
    """Metrics of one video. Reconstruction metrics are None when the run failed."""

    name: str
    frames_read: int
    frames_sharp: int
    num_keyframes: int
    registered: int
    points: int
    ba_rmse: float | None
    orbit_deg: float | None
    seconds: float
    error: str | None = None

    @property
    def registered_pct(self) -> float:
        """Registered views as a percentage of the keyframes."""
        return 100.0 * self.registered / self.num_keyframes if self.num_keyframes else 0.0


def summarize_run(
    name: str,
    output: PipelineOutput | None,
    frames_read: int,
    frames_sharp: int,
    num_keyframes: int,
    seconds: float,
    error: str | None = None,
) -> BenchmarkRow:
    """Summarizes one pipeline run; pass output=None (and an error) for a failed run."""
    if output is None:
        return BenchmarkRow(
            name, frames_read, frames_sharp, num_keyframes, 0, 0, None, None, seconds, error
        )
    return BenchmarkRow(
        name=name,
        frames_read=frames_read,
        frames_sharp=frames_sharp,
        num_keyframes=num_keyframes,
        registered=len(output.registered),
        points=len(output.result.points),
        ba_rmse=output.ba_report.final_rmse,
        orbit_deg=orbit_angle_deg(output.result.poses),
        seconds=seconds,
        error=error,
    )


_HEADER = (
    "| Vídeo | Fotogramas leídos / nítidos / clave | Vistas registradas | Puntos "
    "| RMSE BA (px) | Ángulo recorrido (°) | Tiempo (s) | Notas |\n"
    "|---|---|---|---|---|---|---|---|\n"
)


def _fmt(value: float | None, spec: str) -> str:
    return "—" if value is None else format(value, spec)


def markdown_table(rows: list[BenchmarkRow]) -> str:
    """Markdown table with one line per video."""
    lines = [
        f"| {r.name} | {r.frames_read} / {r.frames_sharp} / {r.num_keyframes} "
        f"| {r.registered} ({r.registered_pct:.0f} %) | {r.points} "
        f"| {_fmt(r.ba_rmse, '.2f')} | {_fmt(r.orbit_deg, '.0f')} | {r.seconds:.0f} "
        f"| {r.error or ''} |"
        for r in rows
    ]
    return _HEADER + "\n".join(lines) + "\n"
