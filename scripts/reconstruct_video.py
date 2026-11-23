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

from recon3d.calibrate import load_calibration
from recon3d.ingest import (
    DEFAULT_BLUR_THRESHOLD,
    ResolutionMismatchError,
    filter_blurry_frames,
    ingest_video,
    segment_grabcut,
    segment_hsv,
    select_keyframes,
)
from recon3d.reconstruct import ReconstructionConfig, reconstruct
from recon3d.sfm import InsufficientMatchesError


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("video", type=Path, help="Vídeo orbital del objeto")
    parser.add_argument("--calibration", type=Path, default=Path("data/calibration.json"))
    seg = parser.add_mutually_exclusive_group()
    seg.add_argument("--hsv-bg", type=parse_hsv_range, help="Rango HSV del FONDO (ver ingest)")
    seg.add_argument("--grabcut", type=lambda t: parse_ints(t, 4), help="Caja x,y,ancho,alto")
    parser.add_argument("--stride", type=int, default=5, help="Usar 1 de cada N fotogramas")
    parser.add_argument("--max-frames", type=int, default=150)
    parser.add_argument("--blur-threshold", type=float, default=DEFAULT_BLUR_THRESHOLD)
    parser.add_argument("--min-flow", type=float, default=5.0, help="Paralaje mínimo (px)")
    parser.add_argument("--ratio", type=float, default=0.75, help="Ratio de Lowe")
    parser.add_argument("--output", type=Path, default=Path("output/reconstruction"))
    parser.add_argument("--view", action="store_true", help="Abrir la nube en Open3D al final")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if not args.calibration.is_file():
        print(f"ERROR: no existe {args.calibration}. Calibra primero (README).")
        return 1
    calibration = load_calibration(args.calibration)

    segment = None
    if args.hsv_bg:
        lower, upper = args.hsv_bg

        def segment(image):
            return segment_hsv(image, lower, upper)

    elif args.grabcut:
        rect = args.grabcut

        def segment(image):
            return segment_grabcut(image, rect)

    try:
        frames = ingest_video(
            args.video, calibration, segment=segment, stride=args.stride, max_frames=args.max_frames
        )
    except (ResolutionMismatchError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1
    sharp = [
        frames[i] for i in filter_blurry_frames([f.image for f in frames], args.blur_threshold)
    ]
    picked = select_keyframes(
        [f.image for f in sharp], min_displacement=args.min_flow, K=calibration.K
    )
    keyframes = [sharp[i] for i in picked]
    print(f"Fotogramas: {len(frames)} leídos, {len(sharp)} nítidos, {len(keyframes)} clave.")

    try:
        output = reconstruct(keyframes, args.output, ReconstructionConfig(ratio=args.ratio))
    except (InsufficientMatchesError, ValueError, RuntimeError) as exc:
        print(f"ERROR en la reconstrucción: {exc}")
        print("Pistas: más textura en el objeto, objeto más grande en el encuadre, máscara.")
        return 1

    result, report = output.result, output.ba_report
    print(f"Vistas registradas: {len(output.registered)} de {len(keyframes)}")
    print(f"Puntos finales:     {len(result.points)}")
    print(f"Reproyección (BA):  RMSE {report.initial_rmse:.3f} -> {report.final_rmse:.3f} px")
    for path in output.files.values():
        print(f"Exportado:          {path}")

    if args.view:
        import open3d as o3d

        cloud = o3d.io.read_point_cloud(str(output.files["reconstruction.ply"]))
        o3d.visualization.draw_geometries([cloud], window_name="recon3d - reconstrucción")
    return 0


if __name__ == "__main__":
    sys.exit(main())
