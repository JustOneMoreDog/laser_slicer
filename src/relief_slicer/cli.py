"""
CLI module for relief_slicer package.

This module provides the entry point for the relief-slicer command.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from relief_slicer.config import SlicerSettings, list_available_lasers
from relief_slicer.logging_config import configure_logging, get_logger
from relief_slicer.pipeline import run_pipeline
from relief_slicer.slicer import list_strategies

logger = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> SlicerSettings:
    """
    Parse command-line arguments and merge with YAML config.

    CLI arguments override YAML config values (highest priority).

    Args:
        argv: Command-line arguments (defaults to sys.argv[1:]).

    Returns:
        SlicerSettings with CLI overrides applied.
    """
    parser = argparse.ArgumentParser(
        prog="relief-slicer",
        description="Slice 3D meshes into layers for laser relief engraving.",
    )

    parser.add_argument(
        "--input-stl",
        type=Path,
        required=True,
        help="Path to the input STL file.",
    )

    parser.add_argument(
        "--slice-thickness",
        type=float,
        default=None,
        help="Thickness of each slice in millimeters (default: from config or 4).",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: output_slices/{stl_name}).",
    )

    parser.add_argument(
        "--resolution",
        type=int,
        default=None,
        help="Canvas resolution in pixels, used for both width and height (default: from config or 2048).",
    )

    parser.add_argument(
        "--material-width",
        type=float,
        default=None,
        help="Width of the material in millimeters (default: from config or 300).",
    )

    parser.add_argument(
        "--material-height",
        type=float,
        default=None,
        help="Height of the material in millimeters (default: from config or 300).",
    )

    parser.add_argument(
        "--laser-type",
        type=str,
        default="co2_55w",
        help=(
            "Laser profile to use (default: co2_55w). "
            f"Available: {', '.join(list_available_lasers()) or 'none found'}"
        ),
    )

    parser.add_argument(
        "--slicing-strategy",
        type=str,
        default=None,
        choices=list_strategies(),
        help=(
            "Slicing strategy to use (default: split-half). "
            f"Available: {', '.join(list_strategies())}"
        ),
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Output intermediate files (PNGs, individual SVGs) for debugging.",
    )

    args = parser.parse_args(argv)

    # Load settings from YAML configs (laser profile, model override)
    model_name = args.input_stl.stem
    settings, config_messages = SlicerSettings.load(
        laser_type=args.laser_type,
        model_name=model_name,
    )

    # Print config loading messages
    for msg in config_messages:
        logger.info("[Config] %s", msg)

    # Apply CLI overrides (CLI args take highest priority)
    overrides: dict[str, object] = {
        "input_stl": args.input_stl,
        "debug": args.debug,
    }
    if args.output_dir is not None:
        overrides["output_dir"] = args.output_dir
    if args.slice_thickness is not None:
        overrides["slice_thickness_mm"] = args.slice_thickness
    if args.resolution is not None:
        overrides["render_resolution"] = args.resolution
    if args.material_width is not None:
        overrides["material_width_mm"] = args.material_width
    if args.material_height is not None:
        overrides["material_height_mm"] = args.material_height
    if args.slicing_strategy is not None:
        overrides["slicing_strategy"] = args.slicing_strategy

    # Create new settings with CLI overrides
    return settings.model_copy(update=overrides)


def main() -> None:
    """CLI entry point."""
    settings = parse_args()
    configure_logging(debug=settings.debug)
    run_pipeline(settings)


if __name__ == "__main__":
    main()
