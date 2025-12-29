"""
Contour tracing from alpha masks.

This module converts 2D boolean alpha masks into Shapely polygons
by tracing contours using PyVista's contouring functionality.
"""

from __future__ import annotations

import numpy as np
import pyvista as pv
from numpy.typing import NDArray
from shapely.geometry import LineString, Polygon
from shapely.ops import linemerge


class ContourTracer:
    """
    Traces contours from alpha masks to produce polygons.

    Converts a 2D boolean mask into a list of Shapely Polygon objects
    by finding iso-contours at the 0.5 level.
    """

    def __init__(self, canvas_width: int, canvas_height: int) -> None:
        """
        Initialize the contour tracer.

        Args:
            canvas_width: Width of the canvas in pixels.
            canvas_height: Height of the canvas in pixels.
        """
        self._width = canvas_width
        self._height = canvas_height

    def trace_mask_to_polygons(
        self,
        alpha_mask: NDArray[np.bool_],
    ) -> list[Polygon]:
        """
        Convert an alpha mask to a list of polygons.

        Uses PyVista's contouring to find boundaries in the mask,
        then merges line segments into closed polygons.

        Args:
            alpha_mask: 2D boolean array where True indicates filled pixels.
                Shape should be (height, width).

        Returns:
            List of Shapely Polygon objects representing closed contours.
        """
        # Prepare grid data (flip Y for coordinate system conversion)
        grid_values = np.flipud(alpha_mask).flatten().astype(float)

        grid = pv.ImageData(dimensions=(self._width, self._height, 1))
        grid.point_data["values"] = grid_values

        # Find contours at 0.5 (boundary between 0 and 1)
        contours = grid.contour(isosurfaces=[0.5])

        if contours.n_points < 3:
            return []

        # Extract line segments from contours
        lines = contours.lines
        points = contours.points.copy()
        points[:, 1] = self._height - points[:, 1]  # Flip Y back

        segments = self._extract_segments(lines, points)
        merged = linemerge(segments)

        return self._segments_to_polygons(merged)

    def _extract_segments(
        self,
        lines: NDArray[np.intp],
        points: NDArray[np.floating],
    ) -> list[LineString]:
        """
        Extract LineString segments from VTK line array format.

        Args:
            lines: VTK-format lines array (n_pts, idx1, idx2, ..., n_pts, ...).
            points: Array of point coordinates.

        Returns:
            List of LineString segments.
        """
        segments: list[LineString] = []
        i = 0

        while i < len(lines):
            n = lines[i]
            indices = lines[i + 1 : i + 1 + n]
            pts = points[indices]

            if len(pts) >= 2:
                segments.append(LineString(pts[:, :2]))

            i += n + 1

        return segments

    def _segments_to_polygons(
        self,
        merged: LineString | object,
    ) -> list[Polygon]:
        """
        Convert merged line geometry to polygons.

        Args:
            merged: Result of linemerge - either a single LineString
                or a MultiLineString/GeometryCollection.

        Returns:
            List of valid Polygon objects.
        """
        polygons: list[Polygon] = []

        def make_polygon(geom: LineString) -> Polygon | None:
            """Create a polygon from a closed LineString if valid."""
            if geom.is_closed and len(geom.coords) >= 4:
                # buffer(0) cleans up any self-intersections
                return Polygon(geom).buffer(0)
            return None

        if isinstance(merged, LineString):
            poly = make_polygon(merged)
            if poly:
                polygons.append(poly)
        elif hasattr(merged, "geoms"):
            for geom in merged.geoms:
                if isinstance(geom, LineString):
                    poly = make_polygon(geom)
                    if poly:
                        polygons.append(poly)

        return polygons
