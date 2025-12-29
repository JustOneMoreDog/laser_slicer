"""
CLI module for relief_slicer package.

This module provides the entry point for the relief-slicer command.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from relief_slicer import (
    ArtifactMerger,
    DepthMapRenderer,
    MeshSlicer,
    MeshToSvgConverter,
)


@dataclass(frozen=True)
class SlicerConfig:
    """
    Configuration for the relief slicer.

    Attributes:
        input_stl: Path to the input STL file.
        slice_thickness_mm: Thickness of each slice in millimeters.
        output_dir: Directory for output files.
        resolution: Canvas resolution (width, height) in pixels.
    """

    input_stl: Path
    slice_thickness_mm: float = 2.5
    output_dir: Path | None = None
    resolution: tuple[int, int] = (2048, 2048)

    @property
    def resolved_output_dir(self) -> Path:
        """Get the output directory, defaulting to output_slices/{stl_name}."""
        if self.output_dir is not None:
            return self.output_dir
        return Path("output_slices") / self.input_stl.stem


def parse_args(argv: list[str] | None = None) -> SlicerConfig:
    """
    Parse command-line arguments.

    Args:
        argv: Command-line arguments (defaults to sys.argv[1:]).

    Returns:
        SlicerConfig with parsed values.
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
        default=2.5,
        help="Thickness of each slice in millimeters (default: 2.5).",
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
        default=2048,
        help="Canvas resolution in pixels, used for both width and height (default: 2048).",
    )

    args = parser.parse_args(argv)

    return SlicerConfig(
        input_stl=args.input_stl,
        slice_thickness_mm=args.slice_thickness,
        output_dir=args.output_dir,
        resolution=(args.resolution, args.resolution),
    )


def setup_output_directories(output_dir: Path) -> None:
    """
    Create the output directory structure.

    Removes existing directory if present, then creates:
    - {output_dir}/png/
    - {output_dir}/svg_detail/
    - {output_dir}/svg_cutout/
    - {output_dir}/merged_slices/

    Args:
        output_dir: Base output directory path.
    """
    if output_dir.exists():
        shutil.rmtree(output_dir)

    (output_dir / "png").mkdir(parents=True, exist_ok=True)
    (output_dir / "svg_detail").mkdir(parents=True, exist_ok=True)
    (output_dir / "svg_cutout").mkdir(parents=True, exist_ok=True)
    (output_dir / "merged_slices").mkdir(parents=True, exist_ok=True)

    print(f"Initialized output directory: {output_dir}")


def process_slice(
    slice_index: int,
    slice_mesh,
    output_dir: Path,
    resolution: tuple[int, int],
    pixel_per_mm: float,
    merger: ArtifactMerger,
) -> None:
    """
    Process a single mesh slice, generating all output artifacts.

    Args:
        slice_index: Zero-based index of the slice.
        slice_mesh: The PyVista mesh geometry for this slice.
        output_dir: Base output directory.
        resolution: Canvas resolution (width, height).
        pixel_per_mm: Pixels per millimeter conversion ratio.
        merger: The artifact merger instance.
    """
    print(f"Processing Slice {slice_index}...")

    canvas_width, canvas_height = resolution
    png_path = output_dir / "png" / f"engrave_{slice_index:03d}.png"
    detail_path = output_dir / "svg_detail" / f"score_{slice_index:03d}.svg"
    cutout_path = output_dir / "svg_cutout" / f"cut_{slice_index:03d}.svg"
    merged_path = output_dir / "merged_slices" / f"slice_{slice_index:03d}.svg"

    # Generate depth map and get alpha mask
    depth_renderer = DepthMapRenderer(
        mesh=slice_mesh,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
    )
    try:
        depth_renderer.save(png_path)
        alpha_mask = depth_renderer.get_alpha_mask()
    finally:
        depth_renderer.close()

    # Generate SVGs
    svg_converter = MeshToSvgConverter(
        mesh=slice_mesh,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        pixel_per_mm=pixel_per_mm,
    )
    try:
        svg_converter.save_detail_svg(detail_path)
        svg_converter.save_cutout_svg(cutout_path, alpha_mask)
    finally:
        svg_converter.close()

    # Merge all artifacts
    merger.merge(
        depth_path=png_path,
        cutout_path=cutout_path,
        detail_path=detail_path,
        output_path=merged_path,
    )


def run(config: SlicerConfig) -> int:
    """
    Run the relief slicer with the given configuration.

    Args:
        config: The slicer configuration.

    Returns:
        Exit code (0 for success, 1 for error).
    """
    print("--- Starting Relief Slicer ---")

    output_dir = config.resolved_output_dir
    setup_output_directories(output_dir)

    canvas_width, canvas_height = config.resolution

    # Load and orient mesh
    slicer = MeshSlicer()

    try:
        slicer.load_mesh(config.input_stl)
        slicer.orient_mesh()

        # Calculate slicing parameters
        slicing_bounds = slicer.get_slicing_bounds()
        estimated_slices = int(
            np.ceil(slicing_bounds.total_depth / config.slice_thickness_mm)
        )
        print(
            f"Model Depth: {slicing_bounds.total_depth:.2f}mm. "
            f"Estimated Slices: {estimated_slices}"
        )

        # Get camera settings for consistent rendering
        camera_settings = slicer.get_global_camera_settings(
            canvas_width,
            canvas_height,
        )
        print(
            f"Global Scale: {camera_settings.width_mm:.2f}mm x "
            f"{camera_settings.height_mm:.2f}mm"
        )

        pixel_per_mm = canvas_width / camera_settings.width_mm
        print(f"Physical Scale: {pixel_per_mm:.2f} pixels per mm")

        # Create merger for combining artifacts
        merger = ArtifactMerger(
            width_mm=camera_settings.width_mm,
            height_mm=camera_settings.height_mm,
            width_px=canvas_width,
            height_px=canvas_height,
        )

        # Process each slice
        for mesh_slice in slicer.generate_slices(config.slice_thickness_mm):
            process_slice(
                slice_index=mesh_slice.index,
                slice_mesh=mesh_slice.geometry,
                output_dir=output_dir,
                resolution=config.resolution,
                pixel_per_mm=pixel_per_mm,
                merger=merger,
            )

        print("--- Slicing Complete ---")
        return 0

    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return 1
    except Exception as e:
        print(f"CRITICAL ERROR: {e}")
        import traceback

        traceback.print_exc()
        return 1


def main() -> None:
    """CLI entry point."""
    config = parse_args()
    sys.exit(run(config))


if __name__ == "__main__":
    main()
