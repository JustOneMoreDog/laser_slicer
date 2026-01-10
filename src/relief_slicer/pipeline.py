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

import numpy as np
import pyvista as pv
from numpy.typing import NDArray
from shapely.geometry import LineString

from relief_slicer.config import SlicerSettings
from relief_slicer.logging_config import get_logger
from relief_slicer.packer import FramedSlice, SlicePacker
from relief_slicer.render_context import DepthMapResult, RenderContext
from relief_slicer.slicer import CameraSettings, MeshSlicer, SliceHalf, get_slicer
from relief_slicer.svg import SvgGenerator
from relief_slicer.svg.bounds import Bounds

logger = get_logger(__name__)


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
        half: Which half of the model this slice belongs to (LEFT, RIGHT, or FULL).
        geometry: PyVista mesh geometry for this slice.
        alpha_mask: Boolean mask indicating mesh presence.
        png_base64: Base64-encoded PNG data for embedding.
        silhouette_lines: Pre-extracted silhouette lines for SVG detail paths.
    """

    index: int
    half: SliceHalf
    geometry: pv.PolyData
    alpha_mask: NDArray[np.bool_]
    png_base64: str
    silhouette_lines: list[LineString]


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

    logger.info("Initialized output directory: %s", output_dir)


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
        full_depth_slices=settings.full_depth_slices,
    )
    slicer.load_mesh(settings.input_stl)
    return slicer


def generate_depth_maps(ctx: PipelineContext, slicer: MeshSlicer) -> list[DepthResult]:
    """
    Pass 1: Generate depth maps and silhouette lines for all slices.

    Uses a single RenderContext for all slices to avoid expensive
    plotter re-initialization. Also extracts silhouette lines in the
    same pass to avoid re-rendering in Pass 2.

    Args:
        ctx: Pipeline context.
        slicer: Loaded mesh slicer.

    Returns:
        List of DepthResult objects containing masks, PNG data, and silhouettes.
    """
    logger.info("\n--- Pass 1: Generating Depth Maps & Silhouettes ---")
    results: list[DepthResult] = []

    with RenderContext(
        canvas_width=ctx.canvas_width,
        canvas_height=ctx.canvas_height,
        camera_settings=ctx.camera_settings,
        contrast_gamma=ctx.settings.contrast_gamma,
        clip_bottom_percent=ctx.settings.clip_bottom_percent,
        camera_distance=ctx.settings.camera_distance,
    ) as render_ctx:
        for mesh_slice in slicer.generate_slices(ctx.settings.slice_thickness_mm):
            logger.info(
                "[Pass 1] Processing Slice %d (%s)...",
                mesh_slice.index,
                mesh_slice.half.value,
            )

            # Render depth map
            save_path = None
            if ctx.settings.debug:
                save_path = (
                    ctx.output_dir / "png" / f"engrave_{mesh_slice.index:03d}.png"
                )

            depth_result = render_ctx.render_depth_map(
                mesh=mesh_slice.geometry,
                save_path=save_path,
            )

            # Extract silhouette lines (reuses the same plotter)
            silhouette_lines = render_ctx.extract_silhouette_lines(mesh_slice.geometry)

            results.append(
                DepthResult(
                    index=mesh_slice.index,
                    half=mesh_slice.half,
                    geometry=mesh_slice.geometry,
                    alpha_mask=depth_result.alpha_mask,
                    png_base64=depth_result.png_base64,
                    silhouette_lines=silhouette_lines,
                )
            )

    return results


def generate_slice_data(
    ctx: PipelineContext, depth_results: list[DepthResult]
) -> list[FramedSlice]:
    """
    Pass 2: Generate SVG paths and build FramedSlice for packing.

    Uses context managers for proper resource cleanup.

    Args:
        ctx: Pipeline context (must have global_bounds set).
        depth_results: Results from Pass 1.

    Returns:
        List of FramedSlice objects ready for packing.
    """
    logger.info("\n--- Pass 2: Generating SVG Paths ---")

    if ctx.global_bounds is None:
        raise ValueError("global_bounds must be set before generating slice data")

    settings = ctx.settings
    pixel_per_mm = ctx.pixel_per_mm

    slices: list[FramedSlice] = []

    for result in depth_results:
        # Skip slices specified in configuration (e.g., debris-only slices)
        if result.index in settings.skip_slices:
            logger.debug("Skipping slice %d (in skip_slices)", result.index)
            continue

        # Determine if frame should be mirrored (right-half slices)
        mirror_frame = result.half == SliceHalf.RIGHT
        half_label = f"({result.half.value})" if result.half != SliceHalf.FULL else ""
        logger.info("[Pass 2] Processing Slice %d %s - SVG Paths...", result.index, half_label)

        # Calculate per-slice content bounds
        slice_bounds = get_content_bounds_from_mask(result.alpha_mask)

        # Create generator and frame (single source of truth for bounds)
        generator = SvgGenerator(
            canvas_width=ctx.canvas_width,
            canvas_height=ctx.canvas_height,
            pixel_per_mm=pixel_per_mm,
            silhouette_lines=result.silhouette_lines,
            config=settings,
        )

        # Create frame - this calculates all bounds
        # Mirror the frame for right-half slices (structural edge on right)
        frame = generator.create_frame(
            global_bounds=ctx.global_bounds,
            slice_bounds=slice_bounds,
            mirror=mirror_frame,
        )

        # Save paths for debug mode
        detail_save_path = None
        cutout_save_path = None
        if settings.debug:
            detail_save_path = (
                ctx.output_dir / "svg_detail" / f"score_{result.index:03d}.svg"
            )
            cutout_save_path = (
                ctx.output_dir / "svg_cutout" / f"cut_{result.index:03d}.svg"
            )

        # Generate paths using the frame (includes slice number)
        detail_paths = generator.get_detail_paths(
            slice_index=result.index,
            frame=frame,
            mirror=result.half == SliceHalf.RIGHT,
            save_path=detail_save_path,
        )

        cut_paths = generator.get_cutout_paths(
            alpha_mask=result.alpha_mask,
            frame=frame,
            save_path=cutout_save_path,
        )

        # Build FramedSlice with bounds from single source of truth
        slices.append(
            FramedSlice(
                index=result.index,
                outer_bounds=frame.outer_bounds,
                content_bounds=slice_bounds,
                framed_width_mm=frame.outer_bounds.width / pixel_per_mm,
                framed_height_mm=frame.outer_bounds.height / pixel_per_mm,
                content_width_mm=slice_bounds.width / pixel_per_mm,
                content_height_mm=slice_bounds.height / pixel_per_mm,
                png_base64=result.png_base64,
                cut_paths=cut_paths,
                detail_paths=detail_paths,
            )
        )

    return slices


def pack_and_save(ctx: PipelineContext, slices: list[FramedSlice]) -> None:
    """
    Pack slices into material sheets and save output files.

    Args:
        ctx: Pipeline context.
        slices: List of FramedSlice objects to pack.
    """
    logger.info("\n--- Packing Slices ---")

    packer = SlicePacker(
        material_width_mm=ctx.settings.material_width_mm,
        material_height_mm=ctx.settings.material_height_mm,
        padding_mm=ctx.settings.slice_padding_mm,
        max_bins=ctx.settings.max_bins,
        bin_warning_threshold=ctx.settings.bin_warning_threshold,
    )

    # Pass merged_slices_dir only when debug is enabled
    merged_slices_dir = ctx.output_dir / "merged_slices" if ctx.settings.debug else None

    packer.pack(slices)
    packer.save(
        output_dir=ctx.output_dir,
        model_name=ctx.settings.input_stl.stem,
        canvas_width_px=ctx.canvas_width,
        canvas_height_px=ctx.canvas_height,
        merged_slices_dir=merged_slices_dir,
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
    logger.info("--- Starting Relief Slicer ---")

    # Load mesh
    slicer = load_mesh(settings)

    # Create pipeline context
    ctx = PipelineContext.from_settings(settings, slicer)

    logger.info(
        "Global Scale: %.2fmm x %.2fmm",
        ctx.camera_settings.width_mm,
        ctx.camera_settings.height_mm,
    )
    logger.info("Physical Scale: %.2f pixels per mm", ctx.pixel_per_mm)

    # Setup output directories
    setup_output_directories(ctx)

    # Pass 1: Generate depth maps
    depth_results = generate_depth_maps(ctx, slicer)

    # Calculate global content bounds
    logger.info("\n--- Calculating Global Content Bounds ---")
    all_masks = [r.alpha_mask for r in depth_results]
    ctx.global_bounds = compute_global_content_bounds(all_masks)

    logger.info(
        "Content bounds: (%d, %d) to (%d, %d) pixels",
        ctx.global_bounds.x_min,
        ctx.global_bounds.y_min,
        ctx.global_bounds.x_max,
        ctx.global_bounds.y_max,
    )
    logger.info(
        "Content size: %.2fmm x %.2fmm",
        ctx.global_bounds.width / ctx.pixel_per_mm,
        ctx.global_bounds.height / ctx.pixel_per_mm,
    )

    # Pass 2: Generate SVG paths and build SliceData
    slices = generate_slice_data(ctx, depth_results)

    # Pack and save
    pack_and_save(ctx, slices)

    logger.info("\n--- Slicing Complete ---")
