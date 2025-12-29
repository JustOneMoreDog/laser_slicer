"""
Bridge generation for connecting disconnected polygon islands.

This module handles the topology reconstruction of polygons (detecting
holes vs. islands) and generates thin bridge connections between
disconnected pieces to create a unified cuttable shape.
"""

from __future__ import annotations

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points, unary_union


class BridgeGenerator:
    """
    Generates bridges between disconnected polygon islands.

    When a mesh slice results in multiple disconnected pieces, this
    class creates thin connecting bridges so the pieces remain as
    a single cuttable unit. It also handles topology reconstruction
    to properly identify holes vs. separate islands.
    """

    def __init__(
        self,
        bridge_thickness_px: float,
        bridge_overlap_px: float = 3.0,
    ) -> None:
        """
        Initialize the bridge generator.

        Args:
            bridge_thickness_px: Width of bridge connections in pixels.
            bridge_overlap_px: How far bridge endpoints extend past
                geometry edges for solid connections.
        """
        self._bridge_thickness_px = bridge_thickness_px
        self._bridge_overlap_px = bridge_overlap_px

    def generate_unified_body(
        self,
        polygons: list[Polygon],
    ) -> BaseGeometry:
        """
        Unify multiple polygons into a single body with bridges.

        This method:
        1. Reconstructs topology to identify holes vs. islands
        2. Sorts polygons by area (largest becomes anchor)
        3. Creates bridges from each island to the growing unified body

        Args:
            polygons: List of polygons to unify.

        Returns:
            A single unified geometry (Polygon or MultiPolygon) with
            all islands connected by bridges. Returns empty Polygon
            if input is empty.
        """
        if not polygons:
            return Polygon()

        # Phase 0: Topology reconstruction - identify holes
        root_polygons = self._reconstruct_topology(polygons)

        if not root_polygons:
            return Polygon()

        # Phase 1: Sort by area - largest is anchor
        root_polygons.sort(key=lambda p: p.area, reverse=True)

        unified_body = root_polygons[0]
        islands = root_polygons[1:]

        # Phase 2: Connect each island with a bridge
        for island in islands:
            unified_body = self._connect_island(unified_body, island)

        return unified_body

    def _reconstruct_topology(
        self,
        polygons: list[Polygon],
    ) -> list[Polygon]:
        """
        Reconstruct polygon topology to identify holes.

        A smaller polygon contained within a larger one is a hole,
        not a separate island. This method subtracts holes from
        their containing polygons.

        Args:
            polygons: Raw list of polygons.

        Returns:
            List of root polygons with holes properly subtracted.
        """
        # Sort by area descending - larger polygons processed first
        sorted_polygons = sorted(polygons, key=lambda p: p.area, reverse=True)
        root_polygons: list[Polygon] = []

        for poly in sorted_polygons:
            is_hole = False

            for i, root in enumerate(root_polygons):
                if root.contains(poly):
                    # This polygon is a hole inside root - subtract it
                    root_polygons[i] = root.difference(poly)
                    is_hole = True
                    break

            if not is_hole:
                root_polygons.append(poly)

        return root_polygons

    def _connect_island(
        self,
        unified_body: BaseGeometry,
        island: Polygon,
    ) -> BaseGeometry:
        """
        Connect an island to the unified body with a bridge.

        Finds the nearest points between the two geometries and
        creates a thin rectangular bridge connecting them.

        Args:
            unified_body: The current unified geometry.
            island: The island polygon to connect.

        Returns:
            New unified geometry with the island connected.
        """
        # Find nearest points between body and island
        point_body, point_island = nearest_points(unified_body, island)

        pt1 = np.array([point_body.x, point_body.y])
        pt2 = np.array([point_island.x, point_island.y])

        # Calculate direction vector
        vec = pt2 - pt1
        dist = np.linalg.norm(vec)

        # Create bridge line with overlap for solid connection
        if dist > 0:
            unit_vec = vec / dist
            bridge_line = LineString(
                [
                    pt1 - (unit_vec * self._bridge_overlap_px),
                    pt2 + (unit_vec * self._bridge_overlap_px),
                ]
            )
        else:
            bridge_line = LineString([pt1, pt2])

        # Buffer line to create bridge polygon (cap_style=2 is flat caps)
        bridge_polygon = bridge_line.buffer(
            self._bridge_thickness_px / 2.0,
            cap_style=2,
        )

        # Drill (cut bridge shape from body) then fill (merge all)
        body_drilled = unified_body.difference(bridge_polygon)
        unified = unary_union([body_drilled, bridge_polygon, island])

        # buffer(0) cleans up any topology issues
        return unified.buffer(0)
