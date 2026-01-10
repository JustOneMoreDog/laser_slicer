"""Convert alpha masks to unified polygon geometry.

This module provides MaskToPolygonConverter which traces contours from
alpha masks and unifies disconnected islands into a single Polygon.
"""

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import NDArray
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union
from skimage import measure

from relief_slicer.svg.bridges import BridgeCreator


class MaskToPolygonConverter:
    """Converts alpha masks to a single unified Polygon.

    This class handles the full pipeline from boolean mask to unified geometry:
    1. Trace contours using marching squares algorithm
    2. Filter out noise (small polygons)
    3. Reconstruct topology (identify holes vs islands)
    4. Connect islands with bridges into a single Polygon

    Example:
        >>> converter = MaskToPolygonConverter(
        ...     bridge_thickness_px=40.0,
        ...     bridge_overlap_px=3.0,
        ...     min_polygon_area_px=100.0,
        ... )
        >>> polygon = converter.convert_mask_to_polygon(alpha_mask)
    """

    def __init__(
        self,
        bridge_thickness_px: float,
        bridge_overlap_px: float,
        min_polygon_area_px: float,
    ) -> None:
        """Initialize the mask-to-polygon converter.

        Args:
            bridge_thickness_px: Width of bridges connecting islands.
            bridge_overlap_px: Extension of bridges past geometry edges.
            min_polygon_area_px: Minimum polygon area to keep (filters noise).
        """
        self._bridge = BridgeCreator(bridge_thickness_px, bridge_overlap_px)
        self._min_area = min_polygon_area_px

    def convert_mask_to_polygon(
        self,
        alpha_mask: NDArray[np.bool_],
    ) -> Polygon:
        """Convert an alpha mask to a single unified Polygon.

        All disconnected islands are connected via bridges. If the initial
        unification produces a MultiPolygon, a retry is attempted. If it
        still fails, an error is raised.

        Args:
            alpha_mask: 2D boolean array where True indicates content pixels.

        Returns:
            Single Polygon with all content connected.

        Raises:
            ValueError: If mask contains no valid content or unification fails.
        """
        # Step 1: Trace contours from mask
        raw_polygons = self._trace_mask_to_polygons(alpha_mask)

        # Step 2: Filter small noise polygons
        valid_polygons = [p for p in raw_polygons if p.area > self._min_area]

        if not valid_polygons:
            raise ValueError("No valid polygons found in mask")

        # Step 3: Reconstruct topology (holes vs islands)
        root_polygons = self._reconstruct_topology(valid_polygons)

        # Step 4: Unify islands with bridges
        unified = self._unify_islands(root_polygons)

        # Handle MultiPolygon result - retry with more aggressive bridging
        retry_count = 0
        max_retries = 5

        while isinstance(unified, MultiPolygon) and retry_count < max_retries:
            retry_count += 1
            warnings.warn(
                f"Unification produced MultiPolygon with {len(unified.geoms)} pieces, "
                f"retry {retry_count}/{max_retries}"
            )
            islands = self._get_islands(unified)
            unified = self._unify_islands(islands)

        if isinstance(unified, MultiPolygon):
            raise ValueError(
                f"Failed to unify all islands after {max_retries} retries. "
                f"Result has {len(unified.geoms)} disconnected pieces."
            )

        return unified

    def _trace_mask_to_polygons(
        self,
        alpha_mask: NDArray[np.bool_],
    ) -> list[Polygon]:
        """Trace contours from mask using marching squares algorithm.

        Args:
            alpha_mask: 2D boolean array.

        Returns:
            List of Polygon objects from traced contours.
        """
        # Pad mask to ensure contours close at image boundaries
        padded = np.pad(
            alpha_mask.astype(float),
            pad_width=1,
            mode="constant",
            constant_values=0,
        )

        # Find contours at 0.5 (boundary between 0 and 1)
        contours = measure.find_contours(padded, level=0.5)

        polygons: list[Polygon] = []

        for contour in contours:
            if len(contour) < 3:
                continue

            # scikit-image returns (row, col) = (y, x), we need (x, y)
            # Subtract 1 to compensate for padding offset
            pts = contour[:, ::-1] - 1

            poly = Polygon(pts)
            if poly.is_valid and poly.area > 0:
                polygons.append(poly)

        return polygons

    def _reconstruct_topology(
        self,
        polygons: list[Polygon],
    ) -> list[Polygon]:
        """Reconstruct polygon topology to identify holes vs islands.

        A smaller polygon contained within a larger one is a hole,
        not a separate island. This method subtracts holes from
        their containing polygons.

        Args:
            polygons: List of raw polygons.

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

    def _unify_islands(
        self,
        polygons: list[Polygon],
    ) -> Polygon | MultiPolygon:
        """Unify disconnected polygon islands with bridges.

        Args:
            polygons: List of polygons to unify.

        Returns:
            Unified geometry (ideally Polygon, possibly MultiPolygon).
        """
        if not polygons:
            return Polygon()

        if len(polygons) == 1:
            return polygons[0]

        # Sort by area - largest becomes anchor
        polygons = sorted(polygons, key=lambda p: p.area, reverse=True)

        unified = polygons[0]

        # Connect each remaining island to the growing unified body
        for island in polygons[1:]:
            result = self._bridge.create_bridge_between_bodies(unified, island)
            # If result is a MultiPolygon, extract and continue
            # This handles cases where the bridge didn't properly connect
            if isinstance(result, MultiPolygon):
                unified = result
            else:
                unified = result

        return unified

    def _get_islands(self, multi: MultiPolygon) -> list[Polygon]:
        """Extract individual Polygons from a MultiPolygon.

        Args:
            multi: MultiPolygon to decompose.

        Returns:
            List of constituent Polygons.
        """
        return list(multi.geoms)
