"""Benchmark of the full pipeline on a local list of real videos (ticket #23).

For each video of the manifest: ingestion (same steps as reconstruct_video.py) ->
reconstruct -> one row of metrics. Writes a Markdown table (and prints it).

Manifest (local JSON, outside git, e.g. data/benchmark.json):

    {
      "videos": [
        {
          "name": "libro2",
          "video": "data/object_orbit2.mov",
          "calibration": "data/calibration_macbook.json",
          "hsv_bg": "35,60,40:85,255,255",
          "stride": 5,
          "max_frames": 300,
          "blur_threshold": 10,
          "min_flow": 5.0
        }
      ]
    }

Required keys: name, video, calibration. Optional: hsv_bg or grabcut ("x,y,ancho,alto"),
stride, max_frames, blur_threshold, min_flow, ratio (defaults as in reconstruct_video.py).
Paths are relative to the current directory.

Usage:
    uv run python scripts/benchmark_videos.py data/benchmark.json
    uv run python scripts/benchmark_videos.py data/benchmark.json --only libro2

Each reconstruction goes to <output>/<name>/ and the table to <output>/results.md.
A full real video takes ~10 min (mostly Bundle Adjustment).
"""

import argparse
import json
import logging
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from ingest_video import parse_hsv_range, parse_ints
from reconstruct_video import load_keyframes

from recon3d.benchmark import BenchmarkRow, markdown_table, summarize_run
from recon3d.calibrate import load_calibration
from recon3d.ingest import DEFAULT_BLUR_THRESHOLD
from recon3d.reconstruct import ReconstructionConfig, reconstruct


def run_entry(entry: dict, output_root: Path) -> BenchmarkRow:
    """Ingests and reconstructs one manifest entry; failures become a row with an error."""
    name = entry["name"]
    start = time.perf_counter()
    frames, sharp, keyframes = [], [], []

    def row(output=None, error=None) -> BenchmarkRow:
        return summarize_run(
            name,
            output,
            frames_read=len(frames),
            frames_sharp=len(sharp),
            num_keyframes=len(keyframes),
            seconds=time.perf_counter() - start,
            error=error,
        )

    try:
        calibration = load_calibration(entry["calibration"])
        frames, sharp, keyframes = load_keyframes(
            Path(entry["video"]),
            calibration,
            hsv_bg=parse_hsv_range(entry["hsv_bg"]) if "hsv_bg" in entry else None,
            grabcut=parse_ints(entry["grabcut"], 4) if "grabcut" in entry else None,
            stride=entry.get("stride", 5),
            max_frames=entry.get("max_frames", 150),
            blur_threshold=entry.get("blur_threshold", DEFAULT_BLUR_THRESHOLD),
            min_flow=entry.get("min_flow", 5.0),
        )
        config = ReconstructionConfig(ratio=entry.get("ratio", 0.75))
        output = reconstruct(keyframes, output_root / name, config)
    except Exception as exc:  # one bad video must not stop the benchmark
        logging.exception("%s failed", name)
        return row(error=f"{type(exc).__name__}: {exc}")
    return row(output)


def _git_revision() -> str:
    try:
        rev = subprocess.run(
            ["git", "describe", "--always", "--dirty"], capture_output=True, text=True, check=True
        )
        return rev.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "desconocida"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("manifest", type=Path, help="Manifiesto JSON local (ver arriba)")
    parser.add_argument("--output", type=Path, default=Path("output/benchmark"))
    parser.add_argument("--only", nargs="+", help="Ejecutar solo estos nombres")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    entries = json.loads(args.manifest.read_text(encoding="utf-8"))["videos"]
    if args.only:
        entries = [e for e in entries if e["name"] in args.only]
    if not entries:
        print("ERROR: el manifiesto no tiene vídeos (o --only no coincide con ninguno).")
        return 1

    rows = []
    for entry in entries:
        print(f"== {entry['name']}: {entry['video']}")
        rows.append(run_entry(entry, args.output))

    table = markdown_table(rows)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    report = f"# Benchmark recon3d\n\n{stamp} · revisión `{_git_revision()}`\n\n{table}"
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Tabla escrita en {args.output / 'results.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
