"""CLI entry point for `python -m itachi_crow_fx`."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from itachi_crow_fx.app import ItachiCrowApp
from itachi_crow_fx.capture import CameraError
from itachi_crow_fx.config import ConfigError, load_config
from itachi_crow_fx.perception import MissingModelsError, verify_model_files


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for configuration, camera override, and headless check."""
    parser = argparse.ArgumentParser(
        prog="itachi-crow-fx",
        description="Real-time offline GPU virtual webcam crow-dissolve VFX.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to TOML configuration file (default: ./config.toml if present).",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=None,
        help="Override camera.device_index from config.toml.",
    )
    parser.add_argument(
        "--debug-mask",
        action="store_true",
        help="Start with the feathered segmentation mask & landmark debug overlay enabled.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate configuration and local MediaPipe model files without opening a camera.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the CLI entry point and return an OS exit status code."""
    args = parse_args(argv)

    try:
        config = load_config(args.config)
        if args.camera_index is not None:
            config = replace(
                config,
                camera=replace(config.camera, device_index=args.camera_index),
            )
        if args.debug_mask:
            config = replace(
                config,
                preview=replace(config.preview, debug_mask_overlay=True),
            )

        config_dir = args.config.resolve().parent if args.config is not None else Path.cwd()

        if args.check:
            paths = verify_model_files(config.perception, base_dir=config_dir)
            print(
                f"OK: config valid ({config.camera.width}x{config.camera.height} @ "
                f"{config.camera.target_fps} FPS); models verified in {paths.segmentation.parent}"
            )
            return 0

        app = ItachiCrowApp(config, config_dir=config_dir)
        return app.run()
    except (ConfigError, FileNotFoundError, MissingModelsError, CameraError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
