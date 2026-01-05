"""Bridge creation utilities for connecting geometries.

This module provides the BridgeCreator class for creating rectangular
bridge polygons that connect disconnected geometry pieces.
"""

from __future__ import annotations

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, unary_union


class BridgeCreator:
    """Creates rectangular bridge polygons between geometries.

    Bridges are thin rectangular connections used to join disconnected
    polygon islands into a single cuttable shape for laser cutting.

    Attributes:
        thickness_px: Width of bridges in pixels.
        overlap_px: How far bridge endpoints extend past geometry edges.
    """

    def __init__(self, thickness_px: float, overlap_px: float = 3.0) -> None:
        """Initialize the bridge creator.

        Args:
            thickness_px: Width of bridge connections in pixels.
            overlap_px: Extension past geometry edges for solid connections.
        """
        self._thickness_px = thickness_px
        self._overlap_px = overlap_px

    def create_bridge_between_bodies(
        self,
        body_a: Polygon,
        body_b: Polygon,
    ) -> Polygon | MultiPolygon:
        """Connect two polygons with a bridge at their nearest points.

        Creates a bridge that overlaps both bodies and unions everything
        together.

        Args:
            body_a: First polygon to connect (can be Polygon or MultiPolygon).
            body_b: Second polygon to connect.

        Returns:
            Unified geometry (typically Polygon, possibly MultiPolygon if
            bridge fails to connect).
        """
        pt_a, pt_b = nearest_points(body_a, body_b)
        bridge = self.create_bridge_between_points(pt_a, pt_b)

        # Simple union - the bridge overlaps both bodies creating connection
        result = unary_union([body_a, body_b, bridge])
        return result.buffer(0)

    def create_bridge_between_points(
        self,
        pt1: Point,
        pt2: Point,
    ) -> Polygon:
        """Create a rectangular bridge polygon between two points.

        The bridge extends slightly past each endpoint (overlap_px) to
        ensure solid connections when unioned with other geometries.

        Args:
            pt1: First endpoint.
            pt2: Second endpoint.

        Returns:
            Rectangular Polygon connecting the two points.
        """
        # Convert to numpy arrays for vector math
        p1 = np.array([pt1.x, pt1.y])
        p2 = np.array([pt2.x, pt2.y])

        # Calculate direction and distance
        vec = p2 - p1
        dist = np.linalg.norm(vec)

        # Create bridge line with overlap for solid connection
        if dist > 0:
            unit_vec = vec / dist
            bridge_line = LineString(
                [
                    p1 - (unit_vec * self._overlap_px),
                    p2 + (unit_vec * self._overlap_px),
                ]
            )
        else:
            # Points are coincident
            bridge_line = LineString([p1, p2])

        # Buffer line to create bridge polygon (cap_style=2 is flat caps)
        return bridge_line.buffer(self._thickness_px / 2.0, cap_style=2)
