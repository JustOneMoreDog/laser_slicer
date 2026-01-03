"""
Pipeline module for relief_slicer.

This module provides the main processing pipeline, orchestrating mesh slicing,
depth map generation, SVG path creation, and final packing into sheets.

The pipeline uses a two-pass approach:
1. Pass 1: Generate all depth maps and collect alpha masks + PNG data
2. Calculate global content bounds from all masks
3. Pass 2: Generate SVG paths in memory
4. Pack slices into material sheets using 2D bin packing
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from relief_slicer.config import SlicerSettings
from relief_slicer.depth_map import DepthMapRenderer
from relief_slicer.packer import SliceData, SlicePacker
from relief_slicer.slicer import CameraSettings, MeshSlicer, get_slicer
from relief_slicer.svg import MeshToSvgConverter
from relief_slicer.svg.text_to_geometry import slice_number_to_paths
from relief_slicer.svg.types import Bounds


def get_content_bounds_from_mask(alpha_mask: NDArray[np.bool_]) -> Bounds:
    """
    Find the bounding box of non-zero content in an alpha mask.

    Args:
        alpha_mask: Boolean 2D array where True indicates content pixels.

    Returns:
        Bounds object with (x_min, y_min, x_max, y_max).

    Raises:
        ValueError: If the mask contains no content (all False).
    """
    rows = np.any(alpha_mask, axis=1)
    cols = np.any(alpha_mask, axis=0)

    if not rows.any() or not cols.any():
        raise ValueError("Alpha mask contains no content")

    y_indices = np.where(rows)[0]
    x_indices = np.where(cols)[0]

    y_min, y_max = int(y_indices[0]), int(y_indices[-1])
    x_min, x_max = int(x_indices[0]), int(x_indices[-1])

    return Bounds(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


def compute_global_content_bounds(masks: list[NDArray[np.bool_]]) -> Bounds:
    """
    Compute the union bounding box across all alpha masks.

    Args:
        masks: List of boolean alpha masks.

    Returns:
        Bounds encompassing all content.

    Raises:
        ValueError: If all masks are empty (no content found).
    """
    global_x_min, global_y_min = float("inf"), float("inf")
    global_x_max, global_y_max = 0, 0

    for mask in masks:
        try:
            bounds = get_content_bounds_from_mask(mask)
            global_x_min = min(global_x_min, bounds.x_min)
            global_y_min = min(global_y_min, bounds.y_min)
            global_x_max = max(global_x_max, bounds.x_max)
            global_y_max = max(global_y_max, bounds.y_max)
        except ValueError:
            # Skip empty masks
            continue

    if global_x_min == float("inf"):
        raise ValueError("No content found in any mask")

    return Bounds(
        x_min=int(global_x_min),
        y_min=int(global_y_min),
        x_max=int(global_x_max),
        y_max=int(global_y_max),
    )


@dataclass
class PipelineContext:
    """
    Context object holding shared state for the pipeline.

    Attributes:
        settings: The complete slicer settings.
        output_dir: Resolved output directory path.
        canvas_width: Canvas width in pixels.
        canvas_height: Canvas height in pixels.
        pixel_per_mm: Conversion ratio from pixels to millimeters.
        camera_settings: Camera settings for consistent rendering.
        global_bounds: Global content bounds (set after Pass 1).
    """

    settings: SlicerSettings
    output_dir: Path
    canvas_width: int
    canvas_height: int
    pixel_per_mm: float
    camera_settings: CameraSettings
    global_bounds: Bounds | None = None

    @classmethod
    def from_settings(
        cls, settings: SlicerSettings, slicer: MeshSlicer
    ) -> "PipelineContext":
        """
        Create a PipelineContext from settings and a loaded slicer.

        Args:
            settings: The slicer settings.
            slicer: A MeshSlicer with a mesh already loaded.

        Returns:
            A fully initialized PipelineContext.
        """
        canvas_width = canvas_height = settings.render_resolution
        camera_settings = slicer.get_global_camera_settings(canvas_width, canvas_height)
        pixel_per_mm = canvas_width / camera_settings.width_mm

        return cls(
            settings=settings,
            output_dir=settings.resolved_output_dir,
            canvas_width=canvas_width,
            canvas_height=canvas_height,
            pixel_per_mm=pixel_per_mm,
            camera_settings=camera_settings,
        )


@dataclass
class DepthResult:
    """
    Result from Pass 1 depth map generation for a single slice.

    Attributes:
        index: Zero-based slice index.
        geometry: PyVista mesh geometry for this slice.
        alpha_mask: Boolean mask indicating mesh presence.
        png_base64: Base64-encoded PNG data for embedding.
    """

    index: int
    geometry: Any  # pv.PolyData - using Any to avoid pyvista import in type hints
    alpha_mask: NDArray[np.bool_]
    png_base64: str


def setup_output_directories(ctx: PipelineContext) -> None:
    """
    Create the output directory structure.

    Removes existing directory if present, then creates the base output directory.
    In debug mode, also creates subdirectories for intermediate files.

    Args:
        ctx: Pipeline context with output_dir and debug settings.
    """
    output_dir = ctx.output_dir
    debug = ctx.settings.debug

    if output_dir.exists():
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    if debug:
        (output_dir / "png").mkdir(parents=True, exist_ok=True)
        (output_dir / "svg_detail").mkdir(parents=True, exist_ok=True)
        (output_dir / "svg_cutout").mkdir(parents=True, exist_ok=True)
        (output_dir / "merged_slices").mkdir(parents=True, exist_ok=True)

    print(f"Initialized output directory: {output_dir}")


def load_mesh(settings: SlicerSettings) -> MeshSlicer:
    """
    Load the mesh from settings and return a configured slicer.

    Args:
        settings: Slicer settings containing input_stl and slicing_strategy.

    Returns:
        A MeshSlicer with the mesh loaded.
    """
    slicer = get_slicer(
        strategy=settings.slicing_strategy,
        camera_margin=settings.camera_margin,
    )
    slicer.load_mesh(settings.input_stl)
    return slicer


def generate_depth_maps(ctx: PipelineContext, slicer: MeshSlicer) -> list[DepthResult]:
    """
    Pass 1: Generate depth maps for all slices.

    Uses context managers for proper resource cleanup.

    Args:
        ctx: Pipeline context.
        slicer: Loaded mesh slicer.

    Returns:
        List of DepthResult objects containing masks and PNG data.
    """
    print("\n--- Pass 1: Generating Depth Maps ---")
    results: list[DepthResult] = []

    for mesh_slice in slicer.generate_slices(ctx.settings.slice_thickness_mm):
        print(f"[Pass 1] Processing Slice {mesh_slice.index} - Depth Map...")

        with DepthMapRenderer(
            mesh=mesh_slice.geometry,
            canvas_width=ctx.canvas_width,
            canvas_height=ctx.canvas_height,
            camera_settings=ctx.camera_settings,
        ) as renderer:
            alpha_mask = renderer.get_alpha_mask()
            png_base64 = renderer.get_png_base64()

            # Save PNG only in debug mode
            if ctx.settings.debug:
                png_path = (
                    ctx.output_dir / "png" / f"engrave_{mesh_slice.index:03d}.png"
                )
                renderer.save(png_path)

        results.append(
            DepthResult(
                index=mesh_slice.index,
                geometry=mesh_slice.geometry,
                alpha_mask=alpha_mask,
                png_base64=png_base64,
            )
        )

    return results


def generate_slice_data(
    ctx: PipelineContext, depth_results: list[DepthResult]
) -> list[SliceData]:
    """
    Pass 2: Generate SVG paths and build SliceData for packing.

    Uses context managers for proper resource cleanup.

    Args:
        ctx: Pipeline context (must have global_bounds set).
        depth_results: Results from Pass 1.

    Returns:
        List of SliceData objects ready for packing.
    """
    print("\n--- Pass 2: Generating SVG Paths ---")

    if ctx.global_bounds is None:
        raise ValueError("global_bounds must be set before generating slice data")

    settings = ctx.settings
    pixel_per_mm = ctx.pixel_per_mm

    # Frame padding calculations
    frame_padding_mm = (
        settings.border_frame_thickness_mm
        + settings.static_padding_mm
        + (settings.kerf_mm / 2)
    )
    frame_padding_px = frame_padding_mm * pixel_per_mm
    svg_edge_inset_px = settings.svg_edge_inset_px

    slices: list[SliceData] = []

    for result in depth_results:
        print(f"[Pass 2] Processing Slice {result.index} - SVG Paths...")

        # Calculate per-slice bounds for frame height
        slice_bounds = get_content_bounds_from_mask(result.alpha_mask)

        # Pre-calculate frame bounds for slice number positioning
        # Frame uses global X bounds but per-slice Y bounds
        content_bounds = Bounds(
            x_min=ctx.global_bounds.x_min,
            y_min=slice_bounds.y_min,
            x_max=ctx.global_bounds.x_max,
            y_max=slice_bounds.y_max,
        )

        # Frame bounds in pixels (clamped to canvas)
        frame_bounds = Bounds(
            x_min=max(svg_edge_inset_px, content_bounds.x_min - frame_padding_px),
            y_min=max(svg_edge_inset_px, content_bounds.y_min - frame_padding_px),
            x_max=min(
                ctx.canvas_width - svg_edge_inset_px,
                content_bounds.x_max + frame_padding_px,
            ),
            y_max=min(
                ctx.canvas_height - svg_edge_inset_px,
                ctx.global_bounds.y_max + frame_padding_px,
            ),
        )

        frame_thickness_px = settings.border_frame_thickness_mm * pixel_per_mm

        with MeshToSvgConverter(
            mesh=result.geometry,
            canvas_width=ctx.canvas_width,
            canvas_height=ctx.canvas_height,
            pixel_per_mm=pixel_per_mm,
            camera_settings=ctx.camera_settings,
            config=settings,
        ) as converter:
            detail_paths = converter.get_detail_paths()

            # Add slice number to detail paths (blue score lines)
            slice_number_paths = slice_number_to_paths(
                slice_index=result.index,
                frame_x_max=frame_bounds.x_max,
                frame_y_min=frame_bounds.y_min,
                frame_thickness_px=frame_thickness_px,
            )
            detail_paths.extend(slice_number_paths)

            cut_paths = converter.get_cutout_paths(
                result.alpha_mask,
                global_bounds=ctx.global_bounds,
                slice_bounds=slice_bounds,
            )

            # Save intermediate SVGs only in debug mode
            if settings.debug:
                detail_svg_path = (
                    ctx.output_dir / "svg_detail" / f"score_{result.index:03d}.svg"
                )
                cutout_path = (
                    ctx.output_dir / "svg_cutout" / f"cut_{result.index:03d}.svg"
                )
                # Save detail with slice number included
                converter._writer.write_svg_from_paths(
                    detail_paths, detail_svg_path, stroke_color="blue"
                )
                converter.save_cutout_svg(
                    cutout_path,
                    result.alpha_mask,
                    global_bounds=ctx.global_bounds,
                    slice_bounds=slice_bounds,
                )

        # Dimensions in mm
        content_width_mm = content_bounds.width / pixel_per_mm
        content_height_mm = content_bounds.height / pixel_per_mm
        framed_width_mm = frame_bounds.width / pixel_per_mm
        framed_height_mm = frame_bounds.height / pixel_per_mm

        slices.append(
            SliceData(
                index=result.index,
                content_width_mm=content_width_mm,
                content_height_mm=content_height_mm,
                framed_width_mm=framed_width_mm,
                framed_height_mm=framed_height_mm,
                png_base64=result.png_base64,
                cut_paths=cut_paths,
                detail_paths=detail_paths,
                content_bounds=content_bounds,
                frame_bounds=frame_bounds,
            )
        )

    return slices


def pack_and_save(ctx: PipelineContext, slices: list[SliceData]) -> None:
    """
    Pack slices into material sheets and save output files.

    Args:
        ctx: Pipeline context.
        slices: List of SliceData objects to pack.
    """
    print("\n--- Packing Slices ---")

    packer = SlicePacker(
        material_width_mm=ctx.settings.material_width_mm,
        material_height_mm=ctx.settings.material_height_mm,
        padding_mm=ctx.settings.slice_padding_mm,
    )

    packer.pack(slices)
    packer.save(
        output_dir=ctx.output_dir,
        model_name=ctx.settings.input_stl.stem,
        canvas_width_px=ctx.canvas_width,
        canvas_height_px=ctx.canvas_height,
    )


def run_pipeline(settings: SlicerSettings) -> None:
    """
    Run the complete relief slicer pipeline.

    Orchestrates the entire processing flow:
    1. Load mesh and setup directories
    2. Pass 1: Generate depth maps
    3. Calculate global bounds
    4. Pass 2: Generate SVG paths
    5. Pack and save sheets

    Args:
        settings: Complete slicer settings.

    Raises:
        FileNotFoundError: If the input STL file is not found.
        ValueError: If no content is found in the mesh slices.
    """
    print("--- Starting Relief Slicer ---")

    # Load mesh
    slicer = load_mesh(settings)

    # Create pipeline context
    ctx = PipelineContext.from_settings(settings, slicer)

    print(
        f"Global Scale: {ctx.camera_settings.width_mm:.2f}mm x "
        f"{ctx.camera_settings.height_mm:.2f}mm"
    )
    print(f"Physical Scale: {ctx.pixel_per_mm:.2f} pixels per mm")

    # Setup output directories
    setup_output_directories(ctx)

    # Pass 1: Generate depth maps
    depth_results = generate_depth_maps(ctx, slicer)

    # Calculate global content bounds
    print("\n--- Calculating Global Content Bounds ---")
    all_masks = [r.alpha_mask for r in depth_results]
    ctx.global_bounds = compute_global_content_bounds(all_masks)

    print(
        f"Content bounds: ({ctx.global_bounds.x_min}, {ctx.global_bounds.y_min}) "
        f"to ({ctx.global_bounds.x_max}, {ctx.global_bounds.y_max}) pixels"
    )
    print(
        f"Content size: {ctx.global_bounds.width / ctx.pixel_per_mm:.2f}mm x "
        f"{ctx.global_bounds.height / ctx.pixel_per_mm:.2f}mm"
    )

    # Pass 2: Generate SVG paths and build SliceData
    slices = generate_slice_data(ctx, depth_results)

    # Pack and save
    pack_and_save(ctx, slices)

    print("\n--- Slicing Complete ---")
