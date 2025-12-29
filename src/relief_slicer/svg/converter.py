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
from shapely.ops import linemerge

from relief_slicer.svg.bridge_generator import BridgeGenerator
from relief_slicer.svg.contour import ContourTracer
from relief_slicer.svg.renderer import MeshRenderer
from relief_slicer.svg.tab_generator import (
    TabDirection,
    TabGenerator,
    apply_tabs_to_geometry,
)
from relief_slicer.svg.types import SvgConfig
from relief_slicer.svg.writer import SvgWriter


class MeshToSvgConverter:
    """
    Converts a 3D mesh into 2D SVG files for laser cutting.

    This class orchestrates the SVG generation pipeline:
    1. Silhouette extraction for detail/score lines
    2. Contour tracing from alpha masks for cutout paths
    3. Bridge generation to connect disconnected islands
    4. Tab generation for alignment during manufacturing

    Example:
        >>> converter = MeshToSvgConverter(
        ...     mesh=mesh,
        ...     canvas_width=2048,
        ...     canvas_height=2048,
        ...     pixel_per_mm=20.0,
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
        config: SvgConfig | None = None,
    ) -> None:
        """
        Initialize the mesh-to-SVG converter.

        Args:
            mesh: The PyVista mesh to convert.
            canvas_width: Output canvas width in pixels.
            canvas_height: Output canvas height in pixels.
            pixel_per_mm: Conversion ratio from millimeters to pixels.
            config: Optional configuration overrides. Uses defaults if None.
        """
        self._config = config or SvgConfig()
        self._width = canvas_width
        self._height = canvas_height
        self._pixel_per_mm = pixel_per_mm

        # Convert mm measurements to pixels
        self._bridge_thickness_px = self._config.bridge_thickness_mm * pixel_per_mm
        self._tab_thickness_px = self._config.alignment_tab_thickness_mm * pixel_per_mm
        self._tab_overlap_px = self._config.tab_overlap_mm * pixel_per_mm
        self._scan_step_px = self._config.scan_step_mm * pixel_per_mm

        # Initialize components
        self._renderer = MeshRenderer(mesh, canvas_width, canvas_height)
        self._contour_tracer = ContourTracer(canvas_width, canvas_height)
        self._bridge_generator = BridgeGenerator(
            bridge_thickness_px=self._bridge_thickness_px,
            bridge_overlap_px=self._config.bridge_overlap_px,
        )
        self._tab_generator = TabGenerator(
            canvas_width=canvas_width,
            canvas_height=canvas_height,
            tab_thickness_px=self._tab_thickness_px,
            tab_overlap_px=self._tab_overlap_px,
            scan_step_px=self._scan_step_px,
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

    def save_cutout_svg(
        self,
        filepath: str | Path,
        alpha_mask: NDArray[np.bool_],
    ) -> None:
        """
        Save cutout path as an SVG with bridges and tabs.

        Traces the alpha mask to polygons, generates bridges between
        disconnected islands, adds alignment tabs, and saves as red
        cut lines.

        Args:
            filepath: Output file path for the SVG.
            alpha_mask: Boolean mask from depth map rendering.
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

        # Generate bridges between islands
        unified_body = self._bridge_generator.generate_unified_body(valid_polygons)

        # Get outline for cutting
        outline_lines = unified_body.boundary

        # Generate alignment tabs
        tabs_to_add = []
        erasers_to_subtract = []

        for direction in [TabDirection.RIGHT, TabDirection.BOTTOM]:
            attachment_point = self._tab_generator.find_best_tab_location(
                unified_body,
                direction,
            )
            if attachment_point:
                tab_line, eraser = self._tab_generator.create_tab_components(
                    attachment_point,
                    direction,
                )
                tabs_to_add.append(tab_line)
                erasers_to_subtract.append(eraser)

        # Apply tabs to outline
        final_cut_lines = apply_tabs_to_geometry(
            outline_lines,
            tabs_to_add,
            erasers_to_subtract,
        )

        self._writer.write_svg(final_cut_lines, filepath, stroke_color="red")
        print(f"  [SVG Cutout] Saved to {filepath}")

    def close(self) -> None:
        """Release renderer resources."""
        self._renderer.close()
