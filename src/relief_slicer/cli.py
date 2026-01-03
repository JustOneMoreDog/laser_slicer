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

from relief_slicer import DepthMapRenderer, MeshToSvgConverter
from relief_slicer.config import SlicerSettings, list_available_lasers
from relief_slicer.packer import SliceData, SlicePacker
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
        slicing_strategy: Strategy for slicing the mesh.
        debug: Whether to output intermediate files for debugging.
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
    debug: bool = False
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

    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Output intermediate files (PNGs, individual SVGs) for debugging.",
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
        debug=args.debug,
        settings=settings,
    )


def setup_output_directories(output_dir: Path, debug: bool = False) -> None:
    """
    Create the output directory structure.

    Removes existing directory if present, then creates the base output directory.
    In debug mode, also creates subdirectories for intermediate files:
    - {output_dir}/png/
    - {output_dir}/svg_detail/
    - {output_dir}/svg_cutout/
    - {output_dir}/merged_slices/

    Args:
        output_dir: Base output directory path.
        debug: Whether to create debug subdirectories.
    """
    if output_dir.exists():
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    if debug:
        (output_dir / "png").mkdir(parents=True, exist_ok=True)
        (output_dir / "svg_detail").mkdir(parents=True, exist_ok=True)
        (output_dir / "svg_cutout").mkdir(parents=True, exist_ok=True)
        (output_dir / "merged_slices").mkdir(parents=True, exist_ok=True)

    print(f"Initialized output directory: {output_dir}")


def process_slice_depth_map(
    slice_index: int,
    slice_mesh,
    output_dir: Path | None,
    resolution: tuple[int, int],
    camera_settings,
    debug: bool = False,
) -> tuple[NDArray[np.bool_], str]:
    """
    Process a single mesh slice, generating depth map and returning alpha mask.

    This is pass 1 of the two-pass approach.

    Args:
        slice_index: Zero-based index of the slice.
        slice_mesh: The PyVista mesh geometry for this slice.
        output_dir: Base output directory (only used in debug mode).
        resolution: Canvas resolution (width, height).
        camera_settings: Global camera settings for consistent scaling.
        debug: Whether to save intermediate files.

    Returns:
        Tuple of (alpha_mask, base64_png) - the mask and encoded PNG data.
    """
    print(f"[Pass 1] Processing Slice {slice_index} - Depth Map...")

    canvas_width, canvas_height = resolution

    # Generate depth map and get alpha mask
    depth_renderer = DepthMapRenderer(
        mesh=slice_mesh,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        camera_settings=camera_settings,
    )
    try:
        alpha_mask = depth_renderer.get_alpha_mask()
        png_base64 = depth_renderer.get_png_base64()

        # Save PNG only in debug mode
        if debug and output_dir:
            png_path = output_dir / "png" / f"engrave_{slice_index:03d}.png"
            depth_renderer.save(png_path)
    finally:
        depth_renderer.close()

    return alpha_mask, png_base64


def process_slice_svg(
    slice_index: int,
    slice_mesh,
    alpha_mask: NDArray[np.bool_],
    output_dir: Path | None,
    resolution: tuple[int, int],
    pixel_per_mm: float,
    camera_settings,
    global_content_bounds_px: tuple[int, int, int, int] | None = None,
    svg_config=None,
    debug: bool = False,
) -> tuple[list[str], list[str], tuple[int, int, int, int] | None]:
    """
    Process a single mesh slice, generating SVG paths in memory.

    This is pass 2 of the two-pass approach.

    Args:
        slice_index: Zero-based index of the slice.
        slice_mesh: The PyVista mesh geometry for this slice.
        alpha_mask: Boolean mask from depth map rendering.
        output_dir: Base output directory (only used in debug mode).
        resolution: Canvas resolution (width, height).
        pixel_per_mm: Pixels per millimeter conversion ratio.
        camera_settings: Global camera settings for consistent rendering.
        global_content_bounds_px: Global content bounds for sizing the border frame width.
        svg_config: Optional SvgSettings with laser/model settings.
        debug: Whether to save intermediate files.

    Returns:
        Tuple of (cut_paths, detail_paths, slice_bounds_px).
    """
    print(f"[Pass 2] Processing Slice {slice_index} - SVG Paths...")

    # Calculate per-slice bounds for frame height
    slice_bounds_px = get_content_bounds_from_mask(alpha_mask)

    canvas_width, canvas_height = resolution

    # Generate SVG paths in memory
    svg_converter = MeshToSvgConverter(
        mesh=slice_mesh,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        pixel_per_mm=pixel_per_mm,
        camera_settings=camera_settings,
        config=svg_config,
    )
    try:
        detail_paths = svg_converter.get_detail_paths()
        cut_paths = svg_converter.get_cutout_paths(
            alpha_mask,
            content_bounds_px=global_content_bounds_px,
            slice_bounds_px=slice_bounds_px,
        )

        # Save intermediate SVGs only in debug mode
        if debug and output_dir:
            detail_path = output_dir / "svg_detail" / f"score_{slice_index:03d}.svg"
            cutout_path = output_dir / "svg_cutout" / f"cut_{slice_index:03d}.svg"
            svg_converter.save_detail_svg(detail_path)
            svg_converter.save_cutout_svg(
                cutout_path,
                alpha_mask,
                content_bounds_px=global_content_bounds_px,
                slice_bounds_px=slice_bounds_px,
            )
    finally:
        svg_converter.close()

    return cut_paths, detail_paths, slice_bounds_px


def run(config: SlicerConfig) -> int:
    """
    Run the relief slicer with the given configuration.

    Uses a two-pass approach:
    1. Pass 1: Generate all depth maps and collect alpha masks + PNG data
    2. Calculate global content bounds from all masks
    3. Pass 2: Generate SVG paths in memory
    4. Pack slices into material sheets using 2D bin packing
    5. Output sheet SVGs

    Args:
        config: The slicer configuration.

    Returns:
        Exit code (0 for success, 1 for error).
    """
    print("--- Starting Relief Slicer ---")

    output_dir = config.resolved_output_dir
    setup_output_directories(output_dir, debug=config.debug)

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

        # ========================================
        # PASS 1: Generate depth maps, collect masks and PNG data
        # ========================================
        print("\n--- Pass 1: Generating Depth Maps ---")
        slice_data: list[tuple[int, object, NDArray[np.bool_], str]] = []

        for mesh_slice in slicer.generate_slices(config.slice_thickness_mm):
            alpha_mask, png_base64 = process_slice_depth_map(
                slice_index=mesh_slice.index,
                slice_mesh=mesh_slice.geometry,
                output_dir=output_dir,
                resolution=config.resolution,
                camera_settings=camera_settings,
                debug=config.debug,
            )
            slice_data.append(
                (mesh_slice.index, mesh_slice.geometry, alpha_mask, png_base64)
            )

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
        # PASS 2: Generate SVG paths and build SliceData
        # ========================================
        print("\n--- Pass 2: Generating SVG Paths ---")

        # Get frame/padding settings from config
        slice_padding_mm = 1.0
        border_frame_thickness_mm = 6.0
        static_padding_mm = 3.0
        kerf_mm = 0.0
        svg_edge_inset_px = 5.0

        if config.settings and config.settings.svg:
            svg_cfg = config.settings.svg
            slice_padding_mm = svg_cfg.slice_padding_mm
            border_frame_thickness_mm = svg_cfg.border_frame_thickness_mm
            static_padding_mm = svg_cfg.static_padding_mm
            kerf_mm = svg_cfg.kerf_mm
            svg_edge_inset_px = svg_cfg.svg_edge_inset_px

        # Total padding added to each side by the border frame (in mm and px)
        frame_padding_mm = border_frame_thickness_mm + static_padding_mm + (kerf_mm / 2)
        frame_padding_px = frame_padding_mm * pixel_per_mm

        svg_config = config.settings.svg if config.settings else None

        packer_slices: list[SliceData] = []
        for slice_index, slice_mesh, alpha_mask, png_base64 in slice_data:
            cut_paths, detail_paths, slice_bounds = process_slice_svg(
                slice_index=slice_index,
                slice_mesh=slice_mesh,
                alpha_mask=alpha_mask,
                output_dir=output_dir,
                resolution=config.resolution,
                pixel_per_mm=pixel_per_mm,
                camera_settings=camera_settings,
                global_content_bounds_px=global_bounds,
                svg_config=svg_config,
                debug=config.debug,
            )

            # Calculate slice dimensions
            # Frame width uses global bounds (consistent X across all slices)
            # Frame height uses per-slice bounds (minimizes per-slice height)
            if global_bounds and slice_bounds:
                global_x_min, _, global_x_max, global_y_max = global_bounds
                _, slice_y_min, _, slice_y_max = slice_bounds

                # Content bounds in pixels (for PNG cropping)
                content_x_min = global_x_min
                content_x_max = global_x_max
                content_y_min = slice_y_min
                content_y_max = slice_y_max
                content_width_px = content_x_max - content_x_min
                content_height_px = content_y_max - content_y_min

                # Frame bounds in pixels (the cut paths use these coordinates)
                # Frame extends from content by frame_padding_px, clamped to canvas
                frame_x_min = max(svg_edge_inset_px, content_x_min - frame_padding_px)
                frame_x_max = min(
                    canvas_width - svg_edge_inset_px, content_x_max + frame_padding_px
                )
                frame_y_min = max(svg_edge_inset_px, content_y_min - frame_padding_px)
                frame_y_max = min(
                    canvas_height - svg_edge_inset_px, global_y_max + frame_padding_px
                )
                frame_width_px = frame_x_max - frame_x_min
                frame_height_px = frame_y_max - frame_y_min

                # Dimensions in mm
                content_width_mm = content_width_px / pixel_per_mm
                content_height_mm = content_height_px / pixel_per_mm
                framed_width_mm = frame_width_px / pixel_per_mm
                framed_height_mm = frame_height_px / pixel_per_mm

                content_bounds_px = (
                    content_x_min,
                    content_y_min,
                    content_width_px,
                    content_height_px,
                )
                frame_bounds_px = (
                    frame_x_min,
                    frame_y_min,
                    frame_width_px,
                    frame_height_px,
                )
            else:
                # Fallback to full canvas
                content_width_mm = canvas_width / pixel_per_mm
                content_height_mm = canvas_height / pixel_per_mm
                framed_width_mm = content_width_mm + 2 * frame_padding_mm
                framed_height_mm = content_height_mm + 2 * frame_padding_mm
                content_bounds_px = (
                    0.0,
                    0.0,
                    float(canvas_width),
                    float(canvas_height),
                )
                frame_bounds_px = (0.0, 0.0, float(canvas_width), float(canvas_height))

            packer_slices.append(
                SliceData(
                    index=slice_index,
                    content_width_mm=content_width_mm,
                    content_height_mm=content_height_mm,
                    framed_width_mm=framed_width_mm,
                    framed_height_mm=framed_height_mm,
                    png_base64=png_base64,
                    cut_paths=cut_paths,
                    detail_paths=detail_paths,
                    content_bounds_px=content_bounds_px,
                    frame_bounds_px=frame_bounds_px,
                )
            )

        # ========================================
        # Pack slices into material sheets and save
        # ========================================
        print("\n--- Packing Slices ---")

        packer = SlicePacker(
            material_width_mm=config.material_width_mm,
            material_height_mm=config.material_height_mm,
            padding_mm=slice_padding_mm,
        )

        packer.pack(packer_slices)
        packer.save(
            output_dir=output_dir,
            model_name=config.input_stl.stem,
            canvas_width_px=canvas_width,
            canvas_height_px=canvas_height,
        )

        print("\n--- Slicing Complete ---")

    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return 1
    except Exception as e:
        print(f"CRITICAL ERROR: {e}")
        import traceback

        traceback.print_exc()
        return 1

    return 0


def main() -> None:
    """CLI entry point."""
    config = parse_args()
    sys.exit(run(config))


if __name__ == "__main__":
    main()
