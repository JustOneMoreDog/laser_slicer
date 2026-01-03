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
from shapely.ops import linemerge, unary_union
from relief_slicer.config import SvgSettings
from relief_slicer.slicer import CameraSettings

from relief_slicer.svg.bridge_generator import BridgeGenerator
from relief_slicer.svg.contour import ContourTracer
from relief_slicer.svg.renderer import MeshRenderer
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
        config: SvgSettings | None = None,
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
        self._config = config or SvgSettings()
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

    def get_detail_paths(self) -> list[str]:
        """
        Get silhouette detail lines as SVG path 'd' attribute strings.

        Extracts visible edge lines from the mesh and returns them
        as path data strings suitable for embedding in SVG.

        Returns:
            List of SVG path 'd' attribute strings.
        """
        raw_lines = self._renderer.extract_silhouette_lines()

        if not raw_lines:
            return []

        merged_geometry = linemerge(raw_lines)
        return self._writer.geometry_to_paths(merged_geometry)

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
        content_bounds_px: tuple[int, int, int, int] | None = None,
        slice_bounds_px: tuple[int, int, int, int] | None = None,
    ) -> list:
        """
        Create a border frame with left/right/bottom thickness and top cut line.

        The frame includes:
        - Left pillar (full thickness)
        - Right pillar (full thickness)
        - Bottom bar (full thickness)
        - Top bar (very thin - creates cut line to separate from material)
        - Peg holes in bottom corners for alignment

        The frame uses the global content bounds for width (ensuring all slices
        have consistent width for alignment) but uses the per-slice bounds
        for height (minimizing material usage per slice).

        Args:
            content_bounds_px: Optional global (x_min, y_min, x_max, y_max) bounds in pixels.
                              Used for the frame's X (width) bounds.
                              If None, uses the full canvas dimensions.
            slice_bounds_px: Optional per-slice (x_min, y_min, x_max, y_max) bounds in pixels.
                            Used for the frame's Y (height) bounds.
                            If None, falls back to content_bounds_px or full canvas.

        Returns:
            List of Shapely Polygon objects representing the frame.
        """
        frame_thickness_px = self._config.border_frame_thickness_mm * self._pixel_per_mm
        static_padding_px = self._config.static_padding_mm * self._pixel_per_mm
        svg_edge_inset_px = self._config.svg_edge_inset_px
        kerf_px = self._config.kerf_mm * self._pixel_per_mm
        peg_hole_size_px = (
            self._config.peg_hole_size_mm * self._pixel_per_mm
        ) + kerf_px

        # Total padding from content to frame outer edge:
        # - frame_thickness: the frame itself
        # - static_padding: gap between content and frame inner edge
        # - kerf/2: compensation for buffer() expansion applied later
        padding = frame_thickness_px + static_padding_px + (kerf_px / 2)

        # Determine frame width bounds (from global content bounds)
        if content_bounds_px is not None:
            x_min_global, _, x_max_global, y_max_global = content_bounds_px
            frame_x_min = max(svg_edge_inset_px, x_min_global - padding)
            frame_x_max = min(self._width - svg_edge_inset_px, x_max_global + padding)
            # Bottom (y_max) always uses global bounds for alignment
            frame_y_max = min(self._height - svg_edge_inset_px, y_max_global + padding)
        else:
            frame_x_min = svg_edge_inset_px
            frame_x_max = self._width - svg_edge_inset_px
            frame_y_max = self._height - svg_edge_inset_px

        # Determine frame top (y_min) from per-slice bounds
        # The bottom stays aligned, only the top is adjusted per-slice
        if slice_bounds_px is not None:
            _, y_min_slice, _, _ = slice_bounds_px
            frame_y_min = max(svg_edge_inset_px, y_min_slice - padding)
        elif content_bounds_px is not None:
            _, y_min_global, _, _ = content_bounds_px
            frame_y_min = max(svg_edge_inset_px, y_min_global - padding)
        else:
            frame_y_min = svg_edge_inset_px

        # Create the frame pieces
        # Left pillar: from top to bottom
        left = box(
            frame_x_min,
            frame_y_min,
            frame_x_min + frame_thickness_px,
            frame_y_max,
        )

        # Right pillar: from top to bottom
        right = box(
            frame_x_max - frame_thickness_px,
            frame_y_min,
            frame_x_max,
            frame_y_max,
        )

        # Bottom bar: from left to right
        bottom = box(
            frame_x_min,
            frame_y_max - frame_thickness_px,
            frame_x_max,
            frame_y_max,
        )

        # Top bar: full thickness like other sides (simpler, bridges can attach here)
        top = box(
            frame_x_min,
            frame_y_min,
            frame_x_max,
            frame_y_min + frame_thickness_px,
        )

        # Union all pieces together
        frame = unary_union([left, right, bottom, top])

        # Create peg holes in bottom corners (if size > 0)
        if peg_hole_size_px > 0:
            # Bottom-left peg hole (centered in the corner)
            peg_left_center_x = frame_x_min + frame_thickness_px / 2
            peg_left_center_y = frame_y_max - frame_thickness_px / 2
            peg_hole_left = box(
                peg_left_center_x - peg_hole_size_px / 2,
                peg_left_center_y - peg_hole_size_px / 2,
                peg_left_center_x + peg_hole_size_px / 2,
                peg_left_center_y + peg_hole_size_px / 2,
            )

            # Bottom-right peg hole (centered in the corner)
            peg_right_center_x = frame_x_max - frame_thickness_px / 2
            peg_right_center_y = frame_y_max - frame_thickness_px / 2
            peg_hole_right = box(
                peg_right_center_x - peg_hole_size_px / 2,
                peg_right_center_y - peg_hole_size_px / 2,
                peg_right_center_x + peg_hole_size_px / 2,
                peg_right_center_y + peg_hole_size_px / 2,
            )

            # Subtract peg holes from frame
            frame = frame.difference(peg_hole_left).difference(peg_hole_right)

        # Return as list (may be single Polygon or MultiPolygon)
        if frame.is_empty:
            return []
        if hasattr(frame, "geoms"):
            return list(frame.geoms)
        return [frame]

    def get_cutout_paths(
        self,
        alpha_mask: NDArray[np.bool_],
        content_bounds_px: tuple[int, int, int, int] | None = None,
        slice_bounds_px: tuple[int, int, int, int] | None = None,
    ) -> list[str]:
        """
        Get cutout path as SVG path 'd' attribute strings.

        Creates a frame with left/right/bottom thickness and a top cut line.
        The bridge generator automatically connects all islands to this frame.

        Args:
            alpha_mask: Boolean mask from depth map rendering.
            content_bounds_px: Optional global (x_min, y_min, x_max, y_max) bounds
                              in pixels for sizing the frame width.
            slice_bounds_px: Optional per-slice (x_min, y_min, x_max, y_max) bounds
                            in pixels for sizing the frame height.

        Returns:
            List of SVG path 'd' attribute strings.
        """
        # Trace mask to polygons
        all_polygons = self._contour_tracer.trace_mask_to_polygons(alpha_mask)

        if not all_polygons:
            return []

        # Filter out small noise polygons
        valid_polygons = [
            p for p in all_polygons if p.area > self._config.min_polygon_area_px
        ]

        # Create the border frame
        frame_polygons = self._create_border_frame(content_bounds_px, slice_bounds_px)

        # Combine content polygons with frame polygons
        all_islands = valid_polygons + frame_polygons

        # Generate bridges between all islands (including frame)
        unified_body = self._bridge_generator.generate_unified_body(all_islands)

        # Apply kerf compensation
        if self._config.kerf_mm > 0:
            kerf_px = self._config.kerf_mm * self._pixel_per_mm
            unified_body = unified_body.buffer(kerf_px / 2)

        # Get outline for cutting
        final_cut_lines = unified_body.boundary

        return self._writer.geometry_to_paths(final_cut_lines)

    def save_cutout_svg(
        self,
        filepath: str | Path,
        alpha_mask: NDArray[np.bool_],
        content_bounds_px: tuple[int, int, int, int] | None = None,
        slice_bounds_px: tuple[int, int, int, int] | None = None,
    ) -> None:
        """
        Save cutout path as an SVG with border frame alignment.

        Creates a frame with left/right/bottom thickness and a top cut line.
        The bridge generator automatically connects all islands to this frame,
        providing reliable alignment. Peg holes in bottom corners allow for
        alignment pegs.

        The frame uses global content bounds for width (consistent across all
        slices for alignment) and per-slice bounds for height (minimizing
        material usage).

        Args:
            filepath: Output file path for the SVG.
            alpha_mask: Boolean mask from depth map rendering.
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
        frame_polygons = self._create_border_frame(content_bounds_px, slice_bounds_px)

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
