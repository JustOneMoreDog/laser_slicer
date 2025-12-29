"""
Alignment tab generation for cutout registration.

This module creates alignment tabs that extend from the cutout geometry
to the canvas edges, allowing multiple slices to be precisely aligned
during the manufacturing process.
"""

from __future__ import annotations

from enum import Enum

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union


class TabDirection(Enum):
    """Direction for alignment tab placement."""

    BOTTOM = "bottom"
    RIGHT = "right"


class TabGenerator:
    """
    Generates alignment tabs for cutout registration.

    Creates tabs that extend from the geometry edge to the canvas
    boundary, enabling precise alignment of multiple slices.
    """

    def __init__(
        self,
        canvas_width: int,
        canvas_height: int,
        tab_thickness_px: float,
        tab_overlap_px: float,
        scan_step_px: float,
    ) -> None:
        """
        Initialize the tab generator.

        Args:
            canvas_width: Canvas width in pixels.
            canvas_height: Canvas height in pixels.
            tab_thickness_px: Width of alignment tabs in pixels.
            tab_overlap_px: How far tabs overlap into the geometry.
            scan_step_px: Step size when scanning for tab locations.
        """
        self._width = canvas_width
        self._height = canvas_height
        self._tab_thickness_px = tab_thickness_px
        self._tab_overlap_px = tab_overlap_px
        self._scan_step_px = scan_step_px

    def find_best_tab_location(
        self,
        geometry: BaseGeometry,
        direction: TabDirection,
    ) -> tuple[float, float] | None:
        """
        Find the best location to attach a tab.

        Scans along the geometry to find a position where:
        1. The tab connects cleanly to the geometry
        2. Is as close to the canvas edge as possible

        Args:
            geometry: The geometry to attach the tab to.
            direction: Which edge to extend the tab toward.

        Returns:
            The (x, y) coordinates of the best tab attachment point,
            or None if no valid location found.
        """
        if geometry.is_empty:
            return None

        half_width = self._tab_thickness_px / 2.0
        min_x, min_y, max_x, max_y = geometry.bounds

        best_point: tuple[float, float] | None = None
        best_score = float("-inf")

        if direction == TabDirection.BOTTOM:
            scan_values = np.arange(
                min_x + half_width,
                max_x - half_width,
                self._scan_step_px,
            )
            for x_val in scan_values:
                hit_point = self._cast_ray_and_find_hit(
                    geometry,
                    scan_coord=x_val,
                    ray_start=self._height,
                    ray_end=0,
                    is_vertical=True,
                )
                if hit_point and self._validate_connection(
                    geometry, hit_point, direction
                ):
                    # Maximize Y (closest to bottom edge)
                    if hit_point[1] > best_score:
                        best_score = hit_point[1]
                        best_point = hit_point

        elif direction == TabDirection.RIGHT:
            scan_values = np.arange(
                min_y + half_width,
                max_y - half_width,
                self._scan_step_px,
            )
            for y_val in scan_values:
                hit_point = self._cast_ray_and_find_hit(
                    geometry,
                    scan_coord=y_val,
                    ray_start=self._width,
                    ray_end=0,
                    is_vertical=False,
                )
                if hit_point and self._validate_connection(
                    geometry, hit_point, direction
                ):
                    # Maximize X (closest to right edge)
                    if hit_point[0] > best_score:
                        best_score = hit_point[0]
                        best_point = hit_point

        return best_point

    def _cast_ray_and_find_hit(
        self,
        geometry: BaseGeometry,
        scan_coord: float,
        ray_start: float,
        ray_end: float,
        is_vertical: bool,
    ) -> tuple[float, float] | None:
        """
        Cast a ray and find the furthest intersection point.

        Args:
            geometry: The geometry to intersect.
            scan_coord: The fixed coordinate (X for vertical, Y for horizontal).
            ray_start: Starting position along ray axis.
            ray_end: Ending position along ray axis.
            is_vertical: True if ray is vertical (along Y axis).

        Returns:
            The intersection point furthest along the ray, or None.
        """
        if is_vertical:
            ray = LineString([(scan_coord, ray_start), (scan_coord, ray_end)])
            axis_idx = 1  # Maximize Y
        else:
            ray = LineString([(ray_start, scan_coord), (ray_end, scan_coord)])
            axis_idx = 0  # Maximize X

        intersection = geometry.intersection(ray)
        return self._get_max_point(intersection, axis_idx)

    def _get_max_point(
        self,
        intersection: BaseGeometry,
        axis_idx: int,
    ) -> tuple[float, float] | None:
        """
        Find the point with maximum value along an axis.

        Args:
            intersection: The intersection geometry.
            axis_idx: Which axis to maximize (0=X, 1=Y).

        Returns:
            The point with maximum coordinate, or None if empty.
        """
        if intersection.is_empty:
            return None

        candidates: list[tuple[float, float]] = []

        def collect_points(geom: BaseGeometry) -> None:
            """Recursively collect all points from geometry."""
            if isinstance(geom, Point):
                candidates.append((geom.x, geom.y))
            elif isinstance(geom, LineString):
                candidates.extend(geom.coords)
            elif hasattr(geom, "geoms"):
                for g in geom.geoms:
                    collect_points(g)

        collect_points(intersection)

        if not candidates:
            return None

        return max(candidates, key=lambda p: p[axis_idx])

    def _validate_connection(
        self,
        geometry: BaseGeometry,
        hit_point: tuple[float, float],
        direction: TabDirection,
    ) -> bool:
        """
        Validate that a tab can connect solidly at this point.

        Checks that the geometry extends far enough on both sides
        of the tab attachment point to ensure a solid connection.

        Args:
            geometry: The geometry to check.
            hit_point: The proposed attachment point.
            direction: The tab direction.

        Returns:
            True if the connection would be solid.
        """
        half_width = self._tab_thickness_px / 2.0
        x, y = hit_point

        if direction == TabDirection.BOTTOM:
            # Check points at y - overlap on both sides of x
            y_check = y - self._tab_overlap_px
            p1 = Point(x - half_width, y_check)
            p2 = Point(x + half_width, y_check)
            return geometry.contains(p1) and geometry.contains(p2)

        elif direction == TabDirection.RIGHT:
            # Check points at x - overlap on both sides of y
            x_check = x - self._tab_overlap_px
            p1 = Point(x_check, y - half_width)
            p2 = Point(x_check, y + half_width)
            return geometry.contains(p1) and geometry.contains(p2)

        return False

    def create_tab_components(
        self,
        attachment_point: tuple[float, float],
        direction: TabDirection,
    ) -> tuple[LineString, Polygon]:
        """
        Create the tab line and eraser polygon.

        The tab line is what gets added to the cut path.
        The eraser polygon removes the overlapping portion of
        the original geometry.

        Args:
            attachment_point: Where the tab attaches to the geometry.
            direction: Which edge the tab extends toward.

        Returns:
            Tuple of (tab_line, eraser_polygon).
        """
        x_edge, y_edge = attachment_point
        half_width = self._tab_thickness_px / 2.0

        if direction == TabDirection.BOTTOM:
            y_anchor = y_edge - self._tab_overlap_px
            p1 = (x_edge - half_width, y_anchor)
            p2 = (x_edge - half_width, self._height)
            p3 = (x_edge + half_width, self._height)
            p4 = (x_edge + half_width, y_anchor)

            tab_line = LineString([p1, p2, p3, p4])
            eraser = box(
                x_edge - half_width + 0.1,
                y_anchor - 0.1,
                x_edge + half_width - 0.1,
                y_edge + 5.0,
            )
            return tab_line, eraser

        elif direction == TabDirection.RIGHT:
            x_anchor = x_edge - self._tab_overlap_px
            p1 = (x_anchor, y_edge - half_width)
            p2 = (self._width, y_edge - half_width)
            p3 = (self._width, y_edge + half_width)
            p4 = (x_anchor, y_edge + half_width)

            tab_line = LineString([p1, p2, p3, p4])
            eraser = box(
                x_anchor - 0.1,
                y_edge - half_width + 0.1,
                x_edge + 5.0,
                y_edge + half_width - 0.1,
            )
            return tab_line, eraser

        # Should not reach here
        raise ValueError(f"Unknown direction: {direction}")


def apply_tabs_to_geometry(
    base_lines: BaseGeometry,
    tabs: list[LineString],
    erasers: list[Polygon],
) -> BaseGeometry:
    """
    Apply tab additions and erasures to geometry.

    Subtracts eraser regions from base lines, then adds tab lines.

    Args:
        base_lines: The original cut lines.
        tabs: Tab lines to add.
        erasers: Regions to remove from base lines.

    Returns:
        Modified geometry with tabs applied.
    """
    if erasers:
        total_eraser = unary_union(erasers)
        if not total_eraser.is_valid:
            total_eraser = total_eraser.buffer(0)
        trimmed_lines = base_lines.difference(total_eraser)
    else:
        trimmed_lines = base_lines

    return unary_union([trimmed_lines] + tabs)
