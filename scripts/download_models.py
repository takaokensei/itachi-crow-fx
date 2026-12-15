"""One-time setup script to download official MediaPipe model bundles to models/.

Run once before launching the app:
    uv run python scripts/download_models.py

The runtime application under src/itachi_crow_fx/ never performs network calls;
it loads these files strictly from local disk.
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path

MODELS: dict[str, str] = {
    "selfie_segmenter.tflite": (
        "https://storage.googleapis.com/mediapipe-models/"
        "image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"
    ),
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
    ),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
    ),
}


def download_file(url: str, destination: Path, force: bool = False) -> None:
    if destination.exists() and not force:
        size_mb = destination.stat().st_size / (1024 * 1024)
        print(f"[skip] {destination.name} already exists ({size_mb:.2f} MB)")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    print(f"[download] {destination.name} <- {url}")

    def _progress(blocks: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = min(blocks * block_size, total_size)
        pct = downloaded * 100.0 / total_size
        sys.stdout.write(f"\r  {pct:5.1f}% ({downloaded / (1024 * 1024):.2f} MB)")
        sys.stdout.flush()

    try:
        urllib.request.urlretrieve(url, tmp_path, reporthook=_progress)
        sys.stdout.write("\n")
        tmp_path.replace(destination)
        print(f"[ok] Saved {destination}")
    except (urllib.error.URLError, OSError) as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to download {destination.name}: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download official MediaPipe models locally.")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Target directory for downloaded model files (default: ./models)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download models even if they already exist.",
    )
    args = parser.parse_args(argv)

    try:
        for filename, url in MODELS.items():
            download_file(url, args.models_dir / filename, force=args.force)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("\nAll MediaPipe models are ready for offline execution.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
