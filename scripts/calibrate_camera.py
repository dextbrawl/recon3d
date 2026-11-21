"""Calibrates the camera from chessboard photos OR a chessboard video; saves K, D to JSON.

Usage:
    uv run python scripts/calibrate_camera.py data/calibration/            # folder of photos
    uv run python scripts/calibrate_camera.py data/calibration.mp4         # video (recommended)
    uv run python scripts/calibrate_camera.py data/calibration.mp4 --frames 40 --pattern 9x6 \
        --square-size 25 --output data/calibration.json --debug-dir output/calibration_debug

See README.md ("Tutorial: calibrar la cámara") for how to print the board and take the photos.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from recon3d.calibrate import (
    MIN_VIEWS,
    CalibrationError,
    board_object_points,
    calibrate_from_correspondences,
    detect_chessboard_corners,
    save_calibration,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
UNSUPPORTED_SUFFIXES = {".heic", ".heif", ".dng", ".raw"}


def images_from_folder(folder: Path):
    """Yields (name, BGR image or None) for every JPG/PNG/... in the folder, sorted by name."""
    unsupported = [p.name for p in folder.iterdir() if p.suffix.lower() in UNSUPPORTED_SUFFIXES]
    if unsupported:
        print(f"AVISO: se ignoran {len(unsupported)} fichero(s) en formato no soportado por OpenCV")
        print(f"       (p. ej. {unsupported[0]}). Conviértelos a JPG o PNG.")
    for path in sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
        yield path.stem, cv2.imread(str(path))


def images_from_video(video: Path, num_frames: int):
    """Yields (name, BGR frame) for `num_frames` frames evenly spread over the video."""
    capture = cv2.VideoCapture(str(video))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not capture.isOpened() or total <= 0:
        print(f"ERROR: OpenCV no puede leer el vídeo {video}")
        return
    print(f"Vídeo de {total} fotogramas; se analizan {min(num_frames, total)} repartidos.")
    for index in np.linspace(0, total - 1, min(num_frames, total)).astype(int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        yield f"frame_{index:05d}", frame if ok else None
    capture.release()


def parse_pattern(text: str) -> tuple[int, int]:
    """'9x6' -> (9, 6): number of INNER corners (columns x rows)."""
    try:
        cols, rows = (int(v) for v in text.lower().split("x"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"pattern must look like 9x6, got '{text}'") from exc
    return cols, rows


def quality_verdict(rmse: float) -> str:
    if rmse < 0.5:
        return "EXCELENTE (< 0.5 px)"
    if rmse < 1.0:
        return "ACEPTABLE (< 1.0 px). Puedes mejorar con fotos más nítidas y variadas"
    return "MALA (>= 1.0 px). Repite las fotos: revisa desenfoque, tablero no plano o zoom"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "source", type=Path, help="Carpeta con fotos del tablero o vídeo del tablero (.mp4/.mov)"
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=40,
        help="Solo para vídeo: fotogramas repartidos a analizar (por defecto 40)",
    )
    parser.add_argument(
        "--pattern",
        type=parse_pattern,
        default=(9, 6),
        help="Esquinas INTERIORES columnas x filas (por defecto 9x6 = tablero de 10x7 casillas)",
    )
    parser.add_argument(
        "--square-size",
        type=float,
        default=25.0,
        help="Lado de una casilla medido en el papel impreso, en mm (por defecto 25). "
        "No cambia K ni D; solo documenta la escala del tablero.",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/calibration.json"), help="JSON de salida"
    )
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=None,
        help="Si se indica, guarda cada foto con las esquinas detectadas dibujadas",
    )
    args = parser.parse_args()

    if args.source.is_dir():
        views = images_from_folder(args.source)
    elif args.source.is_file():
        views = images_from_video(args.source, args.frames)
    else:
        print(f"ERROR: no existe {args.source}")
        return 1

    if args.debug_dir:
        args.debug_dir.mkdir(parents=True, exist_ok=True)

    template = board_object_points(args.pattern, args.square_size)
    object_points, image_points, sizes = [], [], {}
    num_seen = 0
    print(f"Buscando un patrón de {args.pattern[0]}x{args.pattern[1]} esquinas interiores:")
    for name, image in views:
        num_seen += 1
        if image is None:
            print(f"  [ilegible]  {name}")
            continue
        size = (image.shape[1], image.shape[0])
        corners = detect_chessboard_corners(image, args.pattern)
        if corners is None:
            print(f"  [descarta]  {name}  ({size[0]}x{size[1]}): tablero no encontrado")
            continue
        print(f"  [ok]        {name}  ({size[0]}x{size[1]})")
        object_points.append(template)
        image_points.append(corners)
        sizes.setdefault(size, []).append(name)
        if args.debug_dir:
            drawn = image.copy()
            cv2.drawChessboardCorners(
                drawn, args.pattern, corners.reshape(-1, 1, 2).astype(np.float32), True
            )
            cv2.imwrite(str(args.debug_dir / f"{name}_corners.jpg"), drawn)

    if num_seen == 0:
        print(f"ERROR: no hay imágenes JPG/PNG ni fotogramas legibles en {args.source}")
        return 1

    if len(sizes) > 1:
        print("ERROR: las fotos tienen resoluciones distintas; todas deben ser iguales:")
        for (w, h), names in sizes.items():
            print(f"  {w}x{h}: {len(names)} fotos (p. ej. {names[0]})")
        return 1
    if not sizes:
        print("ERROR: no se detectó el tablero en ninguna foto. ¿Es correcto --pattern?")
        print("       Recuerda: se cuentan las esquinas INTERIORES, no las casillas.")
        return 1

    image_size = next(iter(sizes))
    try:
        result = calibrate_from_correspondences(object_points, image_points, image_size)
    except CalibrationError:
        print(f"ERROR: solo {len(object_points)} fotos válidas; hacen falta al menos {MIN_VIEWS}")
        print("       (se recomiendan 15-20).")
        return 1

    K, D = result.K, result.D
    fov_h = np.degrees(2.0 * np.arctan(image_size[0] / (2.0 * K[0, 0])))
    np.set_printoptions(precision=4, suppress=True)
    print()
    print(f"Fotos usadas:      {result.num_views_used} de {num_seen}")
    print(f"Resolución:        {image_size[0]}x{image_size[1]} px (usa ESTA misma en el vídeo)")
    print(f"Focales fx, fy:    {K[0, 0]:.2f}, {K[1, 1]:.2f} px")
    print(f"Punto principal:   {K[0, 2]:.2f}, {K[1, 2]:.2f} px")
    print(f"Campo de visión:   {fov_h:.1f} grados en horizontal")
    print(f"Distorsión D:      {D}  (k1, k2, p1, p2, k3)")
    print(f"Error RMSE:        {result.rmse:.3f} px -> {quality_verdict(result.rmse)}")
    if result.num_views_used < 10:
        print("AVISO: con menos de 10 fotos válidas la calibración es poco fiable.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_calibration(result, args.output)
    print(f"\nCalibración guardada en {args.output}")
    if args.debug_dir:
        print(f"Fotos con esquinas dibujadas en {args.debug_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
