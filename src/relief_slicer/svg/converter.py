"""
Main mesh-to-SVG converter orchestrator.

This module provides the high-level MeshToSvgConverter class that
coordinates all SVG generation operations.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv
from numpy.typing import NDArray
from shapely.geometry import box
from shapely.ops import linemerge
from relief_slicer.models import CameraSettings

from relief_slicer.svg.bridge_generator import BridgeGenerator
from relief_slicer.svg.contour import ContourTracer
from relief_slicer.svg.renderer import MeshRenderer
from relief_slicer.svg.types import SvgConfig
from relief_slicer.svg.writer import SvgWriter


class MeshToSvgConverter:
    """
    Converts a 3D mesh into 2D SVG files for laser cutting.

    This class orchestrates the SVG generation pipeline:
    1. Silhouette extraction for detail/score lines
    2. Contour tracing from alpha masks for cutout paths
    3. Border frame generation for alignment
    4. Bridge generation to connect all islands to the frame

    Example:
        >>> converter = MeshToSvgConverter(
        ...     mesh=mesh,
        ...     canvas_width=2048,
        ...     canvas_height=2048,
        ...     pixel_per_mm=20.0,
        ...     camera_settings=camera_settings,
        ... )
        >>> converter.save_detail_svg(Path("detail.svg"))
        >>> converter.save_cutout_svg(Path("cutout.svg"), alpha_mask)
        >>> converter.close()
    """

    def __init__(
        self,
        mesh: pv.PolyData,
        canvas_width: int,
        canvas_height: int,
        pixel_per_mm: float,
        camera_settings: CameraSettings,
        config: SvgConfig | None = None,
    ) -> None:
        """
        Initialize the mesh-to-SVG converter.

        Args:
            mesh: The PyVista mesh to convert.
            canvas_width: Output canvas width in pixels.
            canvas_height: Output canvas height in pixels.
            pixel_per_mm: Conversion ratio from millimeters to pixels.
            camera_settings: Global camera settings for consistent scaling.
            config: Optional configuration overrides. Uses defaults if None.
        """
        self._config = config or SvgConfig()
        self._width = canvas_width
        self._height = canvas_height
        self._pixel_per_mm = pixel_per_mm

        # Convert mm measurements to pixels
        self._bridge_thickness_px = self._config.bridge_thickness_mm * pixel_per_mm

        # Initialize components
        self._renderer = MeshRenderer(
            mesh, canvas_width, canvas_height, camera_settings
        )
        self._contour_tracer = ContourTracer(canvas_width, canvas_height)
        self._bridge_generator = BridgeGenerator(
            bridge_thickness_px=self._bridge_thickness_px,
            bridge_overlap_px=self._config.bridge_overlap_px,
        )
        self._writer = SvgWriter(
            canvas_width=canvas_width,
            canvas_height=canvas_height,
            stroke_width=self._config.stroke_width,
        )

    def save_detail_svg(self, filepath: str | Path) -> None:
        """
        Save silhouette detail lines as an SVG.

        Extracts visible edge lines from the mesh and saves them
        as blue score lines.

        Args:
            filepath: Output file path for the SVG.
        """
        raw_lines = self._renderer.extract_silhouette_lines()

        if not raw_lines:
            return

        merged_geometry = linemerge(raw_lines)
        self._writer.write_svg(merged_geometry, filepath, stroke_color="blue")
        print(f"  [SVG Detail] Saved to {filepath}")

    def _create_border_frame(
        self,
        frame_thickness_mm: float = 2.0,
        content_bounds_px: tuple[int, int, int, int] | None = None,
        slice_bounds_px: tuple[int, int, int, int] | None = None,
    ) -> list:
        """
        Create a U-shaped border frame along left, bottom, and right edges.

        This frame acts as an alignment reference that the bridge generator
        will automatically connect to, ensuring all islands are properly
        aligned to the canvas edges.

        The frame uses the global content bounds for width (ensuring all slices
        have consistent width for alignment) but uses the per-slice bounds
        for height (minimizing material usage per slice).

        Args:
            frame_thickness_mm: Width of the frame in millimeters. Default 2mm.
            content_bounds_px: Optional global (x_min, y_min, x_max, y_max) bounds in pixels.
                              Used for the frame's X (width) bounds.
                              If None, uses the full canvas dimensions.
            slice_bounds_px: Optional per-slice (x_min, y_min, x_max, y_max) bounds in pixels.
                            Used for the frame's Y (height) bounds.
                            If None, falls back to content_bounds_px or full canvas.

        Returns:
            List of Shapely Polygon objects representing the frame segments.
        """
        frame_thickness_px = frame_thickness_mm * self._pixel_per_mm
        static_padding_mm = 5.0  # Extra padding around content
        static_padding_px = static_padding_mm * self._pixel_per_mm
        padding = frame_thickness_px + static_padding_px

        # Determine frame width bounds (from global content bounds)
        if content_bounds_px is not None:
            x_min_global, _, x_max_global, y_max_global = content_bounds_px
            x_min = max(0, x_min_global - padding)
            x_max = min(self._width, x_max_global + padding)
            # Bottom (y_max) always uses global bounds for alignment
            y_max = min(self._height, y_max_global + padding)
        else:
            x_min, x_max = 0, self._width
            y_max = self._height

        # Determine frame top (y_min) from per-slice bounds
        # The bottom stays aligned, only the top is chopped per-slice
        if slice_bounds_px is not None:
            _, y_min_slice, _, _ = slice_bounds_px
            y_min = max(0, y_min_slice - padding)
        elif content_bounds_px is not None:
            _, y_min_global, _, _ = content_bounds_px
            y_min = max(0, y_min_global - padding)
        else:
            y_min = 0

        # Left edge: from top to bottom
        left_frame = box(
            x_min,  # x_min
            y_min,  # y_min
            x_min + frame_thickness_px,  # x_max
            y_max,  # y_max
        )

        # Bottom edge: from left to right
        bottom_frame = box(
            x_min,  # x_min
            y_max - frame_thickness_px,  # y_min
            x_max,  # x_max
            y_max,  # y_max
        )

        # Right edge: from top to bottom
        right_frame = box(
            x_max - frame_thickness_px,  # x_min
            y_min,  # y_min
            x_max,  # x_max
            y_max,  # y_max
        )

        return [left_frame, bottom_frame, right_frame]

    def save_cutout_svg(
        self,
        filepath: str | Path,
        alpha_mask: NDArray[np.bool_],
        frame_thickness_mm: float = 2.0,
        content_bounds_px: tuple[int, int, int, int] | None = None,
        slice_bounds_px: tuple[int, int, int, int] | None = None,
    ) -> None:
        """
        Save cutout path as an SVG with border frame alignment.

        Creates a U-shaped frame along the left, bottom, and right edges
        of the canvas. The bridge generator automatically connects all
        islands to this frame, providing reliable alignment.

        The frame uses global content bounds for width (consistent across all
        slices for alignment) and per-slice bounds for height (minimizing
        material usage).

        Args:
            filepath: Output file path for the SVG.
            alpha_mask: Boolean mask from depth map rendering.
            frame_thickness_mm: Width of the border frame in mm. Default 2mm.
            content_bounds_px: Optional global (x_min, y_min, x_max, y_max) bounds
                              in pixels for sizing the frame width. If None, uses full canvas.
            slice_bounds_px: Optional per-slice (x_min, y_min, x_max, y_max) bounds
                            in pixels for sizing the frame height. If None, falls back
                            to content_bounds_px.
        """
        # Trace mask to polygons
        all_polygons = self._contour_tracer.trace_mask_to_polygons(alpha_mask)

        if not all_polygons:
            print(f"  [SVG Cutout] Warning: Could not trace contour for {filepath}")
            return

        # Filter out small noise polygons
        valid_polygons = [
            p for p in all_polygons if p.area > self._config.min_polygon_area_px
        ]

        # Create the border frame
        frame_polygons = self._create_border_frame(
            frame_thickness_mm, content_bounds_px, slice_bounds_px
        )

        # Combine content polygons with frame polygons
        # The bridge generator will automatically connect everything
        all_islands = valid_polygons + frame_polygons

        # Generate bridges between all islands (including frame)
        unified_body = self._bridge_generator.generate_unified_body(all_islands)

        # Apply kerf compensation: expand the cut path outward by kerf/2
        # This ensures the final piece matches the intended size after
        # the laser removes material (kerf/2 on each side of the cut)
        if self._config.kerf_mm > 0:
            kerf_px = self._config.kerf_mm * self._pixel_per_mm
            unified_body = unified_body.buffer(kerf_px / 2)

        # Get outline for cutting
        final_cut_lines = unified_body.boundary

        self._writer.write_svg(final_cut_lines, filepath, stroke_color="red")
        print(f"  [SVG Cutout] Saved to {filepath}")

    def close(self) -> None:
        """Release renderer resources."""
        self._renderer.close()
