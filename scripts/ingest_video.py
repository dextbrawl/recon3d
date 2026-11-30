"""Runs ingestion on a real object video and saves what the pipeline will see, to inspect it.

Steps: read every `--stride`-th frame -> undistort with your calibration -> foreground mask
(HSV chroma key or GrabCut box) -> drop blurry frames -> keep keyframes with enough
optical-flow parallax. Writes, per kept keyframe, the undistorted image and an overlay with
the background darkened, into --output (gitignored).

Usage:
    uv run python scripts/ingest_video.py data/objeto.mp4
    uv run python scripts/ingest_video.py data/objeto.mp4 --hsv-bg 35,60,40:85,255,255
    uv run python scripts/ingest_video.py data/objeto.mp4 --grabcut 400,200,900,700 --stride 10

Memory: each full-HD frame is ~6 MB, so keep stride * max-frames reasonable.
"""

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

from recon3d.calibrate import load_calibration
from recon3d.ingest import (
    DEFAULT_BLUR_THRESHOLD,
    ResolutionMismatchError,
    filter_blurry_frames,
    ingest_video,
    laplacian_variance,
    segment_grabcut,
    segment_hsv,
    select_keyframes,
)


def parse_ints(text: str, count: int) -> tuple[int, ...]:
    values = tuple(int(v) for v in text.split(","))
    if len(values) != count:
        raise argparse.ArgumentTypeError(f"expected {count} comma-separated ints, got '{text}'")
    return values


def parse_hsv_range(text: str):
    """'35,60,40:85,255,255' -> ((35, 60, 40), (85, 255, 255))."""
    lower, upper = text.split(":")
    return parse_ints(lower, 3), parse_ints(upper, 3)


def overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Background darkened to 25 %, so the mask is easy to judge by eye."""
    out = image.copy()
    out[~mask] = (out[~mask] * 0.25).astype(np.uint8)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("video", type=Path, help="Vídeo orbital del objeto")
    parser.add_argument("--calibration", type=Path, default=Path("data/calibration.json"))
    seg = parser.add_mutually_exclusive_group()
    seg.add_argument(
        "--hsv-bg",
        type=parse_hsv_range,
        help="Rango HSV del FONDO 'h,s,v:h,s,v' (H en 0..179). Todo lo demás es objeto",
    )
    seg.add_argument(
        "--grabcut",
        type=lambda t: parse_ints(t, 4),
        help="Caja x,y,ancho,alto que encierra el objeto en TODOS los fotogramas",
    )
    parser.add_argument("--stride", type=int, default=5, help="Usar 1 de cada N fotogramas")
    parser.add_argument("--max-frames", type=int, default=150)
    parser.add_argument("--blur-threshold", type=float, default=DEFAULT_BLUR_THRESHOLD)
    parser.add_argument("--min-flow", type=float, default=5.0, help="Paralaje mínimo (px)")
    parser.add_argument("--output", type=Path, default=Path("output/ingest"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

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
    print(f"Leídos {len(frames)} fotogramas (stride {args.stride}).")

    # Sharpness depends on resolution and texture: look at these values to tune the threshold.
    scores = [laplacian_variance(f.image, f.mask) for f in frames]
    print("Nitidez (varianza del Laplaciano dentro de la máscara) por fotograma del vídeo:")
    for f, score in zip(frames, scores, strict=True):
        verdict = "ok" if score >= args.blur_threshold else "BORROSO, se descarta"
        print(f"  #{f.index:05d}  {score:10.1f}  {verdict}")
    sharp = [
        frames[i]
        for i in filter_blurry_frames(
            [f.image for f in frames], args.blur_threshold, masks=[f.mask for f in frames]
        )
    ]
    print(
        f"Nítidos: {len(sharp)} de {len(frames)} (umbral --blur-threshold {args.blur_threshold})."
    )

    picked = select_keyframes(
        [f.image for f in sharp],
        min_displacement=args.min_flow,
        K=calibration.K,
        masks=[f.mask for f in sharp],
    )
    keyframes = [sharp[i] for i in picked]
    print(f"Fotogramas clave: {len(keyframes)}.")

    args.output.mkdir(parents=True, exist_ok=True)
    for kf in keyframes:
        cv2.imwrite(str(args.output / f"frame_{kf.index:05d}.png"), kf.image)
        cv2.imwrite(str(args.output / f"frame_{kf.index:05d}_mask.png"), overlay(kf.image, kf.mask))
        print(f"  #{kf.index:05d}  objeto = {100 * kf.mask.mean():5.1f} % de la imagen")
    print(f"Guardado en {args.output}/ . Revisa que las máscaras recorten bien el objeto.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
