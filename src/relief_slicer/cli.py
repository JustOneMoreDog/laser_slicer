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
from numpy.typing import NDArray

from relief_slicer import ArtifactMerger, DepthMapRenderer, MeshToSvgConverter
from relief_slicer.config import SlicerSettings, list_available_lasers
from relief_slicer.slicer import get_slicer, list_strategies


def get_content_bounds_from_mask(
    alpha_mask: NDArray[np.bool_],
) -> tuple[int, int, int, int] | None:
    """
    Find the bounding box of non-zero content in an alpha mask.

    Args:
        alpha_mask: Boolean 2D array where True indicates content pixels.

    Returns:
        Tuple of (x_min, y_min, x_max, y_max) in pixels, or None if empty.
    """
    rows = np.any(alpha_mask, axis=1)
    cols = np.any(alpha_mask, axis=0)

    if not rows.any() or not cols.any():
        return None

    y_indices = np.where(rows)[0]
    x_indices = np.where(cols)[0]

    y_min, y_max = int(y_indices[0]), int(y_indices[-1])
    x_min, x_max = int(x_indices[0]), int(x_indices[-1])

    return (x_min, y_min, x_max, y_max)


def compute_global_content_bounds(
    masks: list[NDArray[np.bool_]],
) -> tuple[int, int, int, int] | None:
    """
    Compute the union bounding box across all alpha masks.

    Args:
        masks: List of boolean alpha masks.

    Returns:
        Tuple of (x_min, y_min, x_max, y_max) encompassing all content,
        or None if all masks are empty.
    """
    global_x_min, global_y_min = float("inf"), float("inf")
    global_x_max, global_y_max = 0, 0

    for mask in masks:
        bounds = get_content_bounds_from_mask(mask)
        if bounds is not None:
            x_min, y_min, x_max, y_max = bounds
            global_x_min = min(global_x_min, x_min)
            global_y_min = min(global_y_min, y_min)
            global_x_max = max(global_x_max, x_max)
            global_y_max = max(global_y_max, y_max)

    if global_x_min == float("inf"):
        return None

    return (int(global_x_min), int(global_y_min), int(global_x_max), int(global_y_max))


@dataclass(frozen=True)
class SlicerConfig:
    """
    Configuration for the relief slicer.

    Attributes:
        input_stl: Path to the input STL file.
        slice_thickness_mm: Thickness of each slice in millimeters.
        output_dir: Directory for output files.
        resolution: Canvas resolution (width, height) in pixels.
        material_width_mm: Width of the material in millimeters.
        material_height_mm: Height of the material in millimeters.
        laser_type: Laser profile name to load.
        settings: Loaded slicer settings from YAML configs.
    """

    input_stl: Path
    slice_thickness_mm: float = 2.5
    output_dir: Path | None = None
    resolution: tuple[int, int] = (2048, 2048)
    material_width_mm: float = 290.0
    material_height_mm: float = 290.0
    laser_type: str = "co2_55w"
    slicing_strategy: str = "split-half"
    settings: SlicerSettings | None = None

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
        default=4,
        help="Thickness of each slice in millimeters (default: 4).",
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

    parser.add_argument(
        "--material-width",
        type=float,
        default=300.0,
        help="Width of the material in millimeters (default: 300).",
    )

    parser.add_argument(
        "--material-height",
        type=float,
        default=300.0,
        help="Height of the material in millimeters (default: 300).",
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
        default="split-half",
        choices=list_strategies(),
        help=(
            "Slicing strategy to use (default: split-half). "
            f"Available: {', '.join(list_strategies())}"
        ),
    )

    args = parser.parse_args(argv)

    # Load settings from YAML configs
    model_name = args.input_stl.stem
    settings, config_messages = SlicerSettings.load(
        laser_type=args.laser_type,
        model_name=model_name,
    )

    # Print config loading messages
    for msg in config_messages:
        print(f"[Config] {msg}")

    # CLI args override config file values
    slice_thickness = args.slice_thickness
    resolution = args.resolution

    return SlicerConfig(
        input_stl=args.input_stl,
        slice_thickness_mm=slice_thickness,
        output_dir=args.output_dir,
        resolution=(resolution, resolution),
        material_width_mm=args.material_width,
        material_height_mm=args.material_height,
        laser_type=args.laser_type,
        slicing_strategy=args.slicing_strategy,
        settings=settings,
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


def process_slice_depth_map(
    slice_index: int,
    slice_mesh,
    output_dir: Path,
    resolution: tuple[int, int],
    camera_settings,
) -> NDArray[np.bool_]:
    """
    Process a single mesh slice, generating depth map and returning alpha mask.

    This is pass 1 of the two-pass approach.

    Args:
        slice_index: Zero-based index of the slice.
        slice_mesh: The PyVista mesh geometry for this slice.
        output_dir: Base output directory.
        resolution: Canvas resolution (width, height).
        camera_settings: Global camera settings for consistent scaling.

    Returns:
        The alpha mask from the depth map rendering.
    """
    print(f"[Pass 1] Processing Slice {slice_index} - Depth Map...")

    canvas_width, canvas_height = resolution
    png_path = output_dir / "png" / f"engrave_{slice_index:03d}.png"

    # Generate depth map and get alpha mask
    depth_renderer = DepthMapRenderer(
        mesh=slice_mesh,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        camera_settings=camera_settings,
    )
    try:
        depth_renderer.save(png_path)
        alpha_mask = depth_renderer.get_alpha_mask()
    finally:
        depth_renderer.close()

    return alpha_mask


def process_slice_svg(
    slice_index: int,
    slice_mesh,
    alpha_mask: NDArray[np.bool_],
    output_dir: Path,
    resolution: tuple[int, int],
    pixel_per_mm: float,
    camera_settings,
    merger: ArtifactMerger,
    global_content_bounds_px: tuple[int, int, int, int] | None = None,
    svg_config=None,
) -> tuple[int, int, int, int] | None:
    """
    Process a single mesh slice, generating SVG files.

    This is pass 2 of the two-pass approach.

    Args:
        slice_index: Zero-based index of the slice.
        slice_mesh: The PyVista mesh geometry for this slice.
        alpha_mask: Boolean mask from depth map rendering.
        output_dir: Base output directory.
        resolution: Canvas resolution (width, height).
        pixel_per_mm: Pixels per millimeter conversion ratio.
        camera_settings: Global camera settings for consistent scaling.
        merger: The artifact merger instance.
        global_content_bounds_px: Global content bounds for sizing the border frame width.
        svg_config: Optional SvgSettings with laser/model settings.

    Returns:
        Per-slice content bounds (x_min, y_min, x_max, y_max) or None if empty.
    """
    print(f"[Pass 2] Processing Slice {slice_index} - SVGs...")

    # Calculate per-slice bounds for frame height
    slice_bounds_px = get_content_bounds_from_mask(alpha_mask)

    canvas_width, canvas_height = resolution
    png_path = output_dir / "png" / f"engrave_{slice_index:03d}.png"
    detail_path = output_dir / "svg_detail" / f"score_{slice_index:03d}.svg"
    cutout_path = output_dir / "svg_cutout" / f"cut_{slice_index:03d}.svg"
    merged_path = output_dir / "merged_slices" / f"slice_{slice_index:03d}.svg"

    # Generate SVGs
    svg_converter = MeshToSvgConverter(
        mesh=slice_mesh,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        pixel_per_mm=pixel_per_mm,
        camera_settings=camera_settings,
        config=svg_config,
    )
    try:
        svg_converter.save_detail_svg(detail_path)
        svg_converter.save_cutout_svg(
            cutout_path,
            alpha_mask,
            content_bounds_px=global_content_bounds_px,
            slice_bounds_px=slice_bounds_px,
        )
    finally:
        svg_converter.close()

    # Merge all artifacts
    merger.merge(
        depth_path=png_path,
        cutout_path=cutout_path,
        detail_path=detail_path,
        output_path=merged_path,
    )

    return slice_bounds_px


def run(config: SlicerConfig) -> int:
    """
    Run the relief slicer with the given configuration.

    Uses a two-pass approach:
    1. Pass 1: Generate all depth maps and collect alpha masks
    2. Calculate global content bounds from all masks
    3. Pass 2: Generate SVGs with border frames sized to content bounds

    Args:
        config: The slicer configuration.

    Returns:
        Exit code (0 for success, 1 for error).
    """
    print("--- Starting Relief Slicer ---")

    output_dir = config.resolved_output_dir
    setup_output_directories(output_dir)

    canvas_width, canvas_height = config.resolution

    # Load mesh with camera margin from config
    camera_margin = config.settings.camera_margin if config.settings else 1.25
    slicer = get_slicer(strategy=config.slicing_strategy, camera_margin=camera_margin)
    slicer.load_mesh(config.input_stl)

    try:
        # Get camera settings from full mesh for consistent rendering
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

        # ========================================
        # PASS 1: Generate depth maps, collect masks and slice data
        # ========================================
        print("\n--- Pass 1: Generating Depth Maps ---")
        slice_data: list[tuple[int, object, NDArray[np.bool_]]] = []

        for mesh_slice in slicer.generate_slices(config.slice_thickness_mm):
            alpha_mask = process_slice_depth_map(
                slice_index=mesh_slice.index,
                slice_mesh=mesh_slice.geometry,
                output_dir=output_dir,
                resolution=config.resolution,
                camera_settings=camera_settings,
            )
            slice_data.append((mesh_slice.index, mesh_slice.geometry, alpha_mask))

        # ========================================
        # Calculate global content bounds
        # ========================================
        print("\n--- Calculating Global Content Bounds ---")
        all_masks = [data[2] for data in slice_data]
        global_bounds = compute_global_content_bounds(all_masks)

        if global_bounds:
            x_min, y_min, x_max, y_max = global_bounds
            content_width_px = x_max - x_min
            content_height_px = y_max - y_min
            content_width_mm = content_width_px / pixel_per_mm
            content_height_mm = content_height_px / pixel_per_mm
            print(f"Content bounds: ({x_min}, {y_min}) to ({x_max}, {y_max}) pixels")
            print(f"Content size: {content_width_mm:.2f}mm x {content_height_mm:.2f}mm")
        else:
            print("Warning: No content found in any slice, using full canvas")

        # ========================================
        # PASS 2: Generate SVGs with sized border frames
        # ========================================
        print("\n--- Pass 2: Generating SVGs ---")

        # Get SvgSettings directly from loaded config
        svg_config = config.settings.svg if config.settings else None

        slice_bounds_list: list[tuple[int, int, int, int] | None] = []
        for slice_index, slice_mesh, alpha_mask in slice_data:
            slice_bounds = process_slice_svg(
                slice_index=slice_index,
                slice_mesh=slice_mesh,
                alpha_mask=alpha_mask,
                output_dir=output_dir,
                resolution=config.resolution,
                pixel_per_mm=pixel_per_mm,
                camera_settings=camera_settings,
                merger=merger,
                global_content_bounds_px=global_bounds,
                svg_config=svg_config,
            )
            slice_bounds_list.append(slice_bounds)

        print("\n--- Slicing Complete ---")

    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return 1
    except Exception as e:
        print(f"CRITICAL ERROR: {e}")
        import traceback

        traceback.print_exc()
        return 1

    # Final merge: combine all slices into a single SVG from source data
    print("--- Creating Final Combined SVG ---")
    final_svg_path = output_dir / f"{config.input_stl.stem}.svg"
    merger.build_unified_svg(
        png_dir=output_dir / "png",
        cutout_dir=output_dir / "svg_cutout",
        detail_dir=output_dir / "svg_detail",
        output_path=final_svg_path,
        material_width_mm=config.material_width_mm,
        material_height_mm=config.material_height_mm,
        padding_mm=1.0,
        global_bounds_px=global_bounds,
        slice_bounds_list=slice_bounds_list,
    )

    return 0


def main() -> None:
    """CLI entry point."""
    config = parse_args()
    sys.exit(run(config))


if __name__ == "__main__":
    main()
