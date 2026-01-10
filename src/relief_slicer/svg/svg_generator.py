"""SVG path generation for laser cutting.

This module provides the SvgGenerator class which is the main entry point
for generating SVG cutout and detail paths from alpha masks and silhouette lines.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from shapely.ops import linemerge

from relief_slicer.config import SlicerSettings
from relief_slicer.svg.alignment_frame import AlignmentFrame
from relief_slicer.svg.converter import MaskToPolygonConverter
from relief_slicer.svg.text_to_geometry import slice_number_to_paths
from relief_slicer.svg.bounds import Bounds
from relief_slicer.svg.writer import SvgWriter


class SvgGenerator:
    """Generates SVG paths for cutout and detail layers.

    This is the main entry point for SVG generation, orchestrating:
    - Frame creation with bounds calculation
    - Detail path generation from silhouette lines (with slice numbers)
    - Cutout path generation with L-frame and bridges

    Example:
        >>> generator = SvgGenerator(
        ...     canvas_width=2048,
        ...     canvas_height=2048,
        ...     pixel_per_mm=20.0,
        ...     silhouette_lines=lines_from_render_context,
        ...     config=settings,
        ... )
        >>> frame = generator.create_frame(global_bounds, slice_bounds)
        >>> detail_paths = generator.get_detail_paths(slice_index, frame)
        >>> cut_paths = generator.get_cutout_paths(alpha_mask, frame)
    """

    def __init__(
        self,
        canvas_width: int,
        canvas_height: int,
        pixel_per_mm: float,
        silhouette_lines: list,
        config: SlicerSettings,
    ) -> None:
        """Initialize the SVG generator.

        Args:
            canvas_width: Output canvas width in pixels.
            canvas_height: Output canvas height in pixels.
            pixel_per_mm: Conversion ratio from millimeters to pixels.
            silhouette_lines: Pre-extracted silhouette lines from RenderContext.
            config: SVG generation configuration settings.
        """
        self._config = config
        self._width = canvas_width
        self._height = canvas_height
        self._pixel_per_mm = pixel_per_mm
        self._silhouette_lines = silhouette_lines

        # Initialize mask converter with its own bridge creator
        bridge_thickness_px = self._config.bridge_thickness_mm * pixel_per_mm
        self._converter = MaskToPolygonConverter(
            bridge_thickness_px=bridge_thickness_px,
            bridge_overlap_px=self._config.bridge_overlap_px,
            min_polygon_area_px=self._config.min_polygon_area_px,
        )

        self._writer = SvgWriter(
            canvas_width=canvas_width,
            canvas_height=canvas_height,
            stroke_width=self._config.stroke_width,
        )

    def create_frame(
        self,
        global_bounds: Bounds,
        slice_bounds: Bounds,
        mirror: bool = False,
    ) -> AlignmentFrame:
        """Create an alignment frame for the slice.

        This is the single source of truth for frame bounds. The returned
        AlignmentFrame has outer_bounds and inner_bounds properties that
        should be used for positioning and packing.

        Args:
            global_bounds: Global content bounds across all slices (for X alignment).
            slice_bounds: Per-slice content bounds (for Y top).
            mirror: If True, mirror the L-frame (structural on right instead of left).
                   Use True for right-half slices in split-half mode.

        Returns:
            AlignmentFrame with bounds calculated and frame geometry created.
        """
        frame_thickness_px = self._config.border_frame_thickness_mm * self._pixel_per_mm
        frame = AlignmentFrame(
            frame_thickness_px=frame_thickness_px,
            peg_hole_size_px=(self._config.peg_hole_size_mm * self._pixel_per_mm)
            + (self._config.kerf_mm * self._pixel_per_mm),
            bridge_thickness_px=self._config.bridge_thickness_mm * self._pixel_per_mm,
            bridge_overlap_px=self._config.bridge_overlap_px,
        )
        frame.create_l_frame(
            global_bounds=global_bounds,
            slice_bounds=slice_bounds,
            canvas_width=self._width,
            canvas_height=self._height,
            static_padding_px=self._config.static_padding_mm * self._pixel_per_mm,
            svg_edge_inset_px=self._config.svg_edge_inset_px,
            kerf_px=self._config.kerf_mm * self._pixel_per_mm,
            mirror=mirror,
        )
        return frame

    def get_detail_paths(
        self,
        slice_index: int,
        frame: AlignmentFrame,
        mirror: bool,
        save_path: Path | None = None,
    ) -> list[str]:
        """Get silhouette detail lines with slice number as SVG path strings.

        Args:
            slice_index: Zero-based slice index (displayed as 1-based).
            frame: AlignmentFrame with bounds (from create_frame).
            save_path: If provided, also saves SVG to this path.

        Returns:
            List of SVG path 'd' attribute strings.
        """
        paths: list[str] = []

        # Add silhouette lines
        if self._silhouette_lines:
            merged_geometry = linemerge(self._silhouette_lines)
            paths.extend(self._writer.geometry_to_paths(merged_geometry))

        # Add slice number positioned on the frame
        frame_thickness_px = self._config.border_frame_thickness_mm * self._pixel_per_mm
        slice_number_paths = slice_number_to_paths(
            slice_index=slice_index,
            frame_x_min=frame.outer_bounds.x_min,
            frame_x_max=frame.outer_bounds.x_max,
            frame_y_min=frame.outer_bounds.y_min,
            frame_thickness_px=frame_thickness_px,
            mirror=mirror,
        )
        paths.extend(slice_number_paths)

        if save_path:
            self._writer.write_svg_from_paths(paths, save_path, stroke_color="blue")
            print(f"  [SVG Detail] Saved to {save_path}")

        return paths

    def get_cutout_paths(
        self,
        alpha_mask: NDArray[np.bool_],
        frame: AlignmentFrame,
        save_path: Path | None = None,
    ) -> list[str]:
        """Get cutout paths with L-frame and bridges.

        Creates a unified shape containing:
        - Slice content (from alpha mask)
        - L-shaped alignment frame (from provided frame)
        - Bridges connecting content to frame

        Args:
            alpha_mask: Boolean mask from depth map rendering.
            frame: AlignmentFrame with bounds (from create_frame).
            save_path: If provided, also saves SVG to this path.

        Returns:
            List of SVG path 'd' attribute strings.
        """
        # Step 1: Convert mask to unified polygon
        slice_body = self._converter.convert_mask_to_polygon(alpha_mask)

        if slice_body.is_empty:
            return []

        # Step 2: Connect frame to slice content
        unified = frame.connect_frame_to_slice(slice_body)

        # Step 3: Apply kerf compensation
        if self._config.kerf_mm > 0:
            kerf_px = self._config.kerf_mm * self._pixel_per_mm
            unified = unified.buffer(kerf_px / 2)

        # Step 4: Convert to SVG paths
        final_cut_lines = unified.boundary
        paths = self._writer.geometry_to_paths(final_cut_lines)

        if save_path:
            self._writer.write_svg_from_paths(paths, save_path, stroke_color="red")
            print(f"  [SVG Cutout] Saved to {save_path}")

        return paths
