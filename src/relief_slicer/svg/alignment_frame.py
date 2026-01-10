"""Alignment frame generation for laser cutting.

This module provides the AlignmentFrame class for creating L-shaped
frames that hold slice content in place during laser cutting.
"""

from __future__ import annotations

from shapely.geometry.base import BaseGeometry
from shapely.geometry import Point, Polygon, box
from shapely.ops import nearest_points, unary_union

from relief_slicer.svg.bridges import BridgeCreator
from relief_slicer.svg.bounds import Bounds


# Width of the hairline edges (non-structural) in pixels
# These are thin enough to cut through but create a closed shape
HAIRLINE_WIDTH_PX = 1


class AlignmentFrame:
    """Creates L-shaped alignment frames and connects them to slice content.

    The L-shaped frame has:
    - Full thickness vertical pillar (left or right) and bottom bar for structural support
    - Hairline edges on non-structural sides for clean separation
    - Peg holes: 2 on the vertical structural edge + 1 at bottom center (shared)
    - Bridge anchors on structural edges

    The frame can be mirrored for right-half slices:
    - Normal (left half): structural on LEFT and BOTTOM, golden angle faces right
    - Mirrored (right half): structural on RIGHT and BOTTOM, golden angle faces left

    Example:
        >>> frame = AlignmentFrame(
        ...     frame_thickness_px=120.0,
        ...     peg_hole_size_px=60.0,
        ...     bridge_thickness_px=40.0,
        ...     bridge_overlap_px=3.0,
        ... )
        >>> frame.create_l_frame(
        ...     global_bounds, slice_bounds,
        ...     canvas_width=2048, canvas_height=2048,
        ...     static_padding_px=20.0, svg_edge_inset_px=5.0, kerf_px=4.0,
        ...     mirror=False,  # or True for right-half slices
        ... )
        >>> unified = frame.connect_frame_to_slice(slice_body)
    """

    def __init__(
        self,
        frame_thickness_px: float,
        peg_hole_size_px: float,
        bridge_thickness_px: float,
        bridge_overlap_px: float,
    ) -> None:
        """Initialize the alignment frame builder.

        Args:
            frame_thickness_px: Thickness of the L-frame's structural parts.
            peg_hole_size_px: Size of square alignment peg holes.
            bridge_thickness_px: Width of bridges to slice content.
            bridge_overlap_px: Extension of bridges past geometry edges.
        """
        self._thickness_px = frame_thickness_px
        self._peg_size_px = peg_hole_size_px
        self._bridge = BridgeCreator(bridge_thickness_px, bridge_overlap_px)

        self._frame: Polygon | None = None
        self._bridge_anchors: list[Point] = []
        self._outer_bounds: Bounds | None = None
        self._inner_bounds: Bounds | None = None
        self._mirror: bool = False

    @property
    def outer_bounds(self) -> Bounds:
        """Outer bounds of the frame (for packing/positioning)."""
        if self._outer_bounds is None:
            raise ValueError("Must call create_l_frame() first")
        return self._outer_bounds

    @property
    def inner_bounds(self) -> Bounds:
        """Inner bounds of the frame (where content sits)."""
        if self._inner_bounds is None:
            raise ValueError("Must call create_l_frame() first")
        return self._inner_bounds

    def create_l_frame(
        self,
        global_bounds: Bounds,
        slice_bounds: Bounds,
        canvas_width: int,
        canvas_height: int,
        static_padding_px: float,
        svg_edge_inset_px: float,
        kerf_px: float,
        mirror: bool = False,
    ) -> Polygon:
        """Create an L-shaped alignment frame.

        The frame structure for normal (left-half) orientation:
        - Left pillar: Full thickness, full height (structural)
        - Bottom bar: Full thickness, full width (structural)
        - Top edge: Hairline, connects left pillar to right edge
        - Right edge: Hairline, connects top to bottom bar

        For mirrored (right-half) orientation, left/right are swapped:
        - Right pillar: Full thickness, full height (structural)
        - Bottom bar: Full thickness, full width (structural)
        - Top edge: Hairline, connects right pillar to left edge
        - Left edge: Hairline, connects top to bottom bar

        Peg holes are placed:
        - 2 on the vertical structural edge (at 25% and 75% down)
        - 1 at bottom center (shared between halves for joining)

        Args:
            global_bounds: Global content bounds across all slices (for X alignment).
            slice_bounds: Per-slice content bounds (for Y top).
            canvas_width: Canvas width in pixels.
            canvas_height: Canvas height in pixels.
            static_padding_px: Padding between content and frame inner edge.
            svg_edge_inset_px: Inset from SVG canvas edges.
            kerf_px: Kerf compensation in pixels.
            mirror: If True, flip the L-frame (structural on right instead of left).

        Returns:
            L-shaped Polygon with peg holes cut out.
        """
        self._mirror = mirror
        self._outer_bounds, self._inner_bounds = self._calculate_frame_bounds(
            global_bounds=global_bounds,
            slice_bounds=slice_bounds,
            canvas_width=canvas_width,
            canvas_height=canvas_height,
            static_padding_px=static_padding_px,
            svg_edge_inset_px=svg_edge_inset_px,
            kerf_px=kerf_px,
        )
        self._frame = self._build_l_shape(self._outer_bounds, self._inner_bounds)
        self._bridge_anchors = self._calculate_bridge_anchors(self._inner_bounds)
        return self._frame

    def connect_frame_to_slice(self, slice_body: Polygon) -> Polygon:
        """Connect the frame to slice content via bridges.

        Creates bridges from frame anchor points to the nearest points
        on the slice body using a drill-and-fill approach.

        Args:
            slice_body: Unified slice polygon from MaskToPolygonConverter.

        Returns:
            Unified Polygon with frame, bridges, and slice content.

        Raises:
            ValueError: If create_l_frame() was not called first.
        """
        if self._frame is None:
            raise ValueError(
                "Must call create_l_frame() before connect_frame_to_slice()"
            )

        bridges: list[Polygon] = []

        for anchor in self._bridge_anchors:
            _, body_pt = nearest_points(anchor, slice_body)
            distance = anchor.distance(body_pt)

            # Skip if already touching (no bridge needed)
            if distance < 1.0:
                continue

            bridge = self._bridge.create_bridge_between_points(anchor, body_pt)
            bridges.append(bridge)

        # Drill-and-fill: cut bridge shapes, then union all
        result = slice_body
        frame_drilled = self._frame

        for bridge in bridges:
            result = result.difference(bridge)
            frame_drilled = frame_drilled.difference(bridge)

        unified = unary_union([result, frame_drilled, *bridges])
        return unified.buffer(0)

    def _build_l_shape(
        self,
        outer: Bounds,
        inner: Bounds,
    ) -> Polygon:
        """Build L-shaped frame from rectangles with peg holes.

        The L is built from 4 rectangles:
        - Normal: Left pillar (thick) + Bottom bar (thick) + Top hairline + Right hairline
        - Mirrored: Right pillar (thick) + Bottom bar (thick) + Top hairline + Left hairline

        Then peg holes are subtracted:
        - 2 on the vertical structural edge (25% and 75% down)
        - 1 at bottom center (for joining halves)

        Args:
            outer: Outer frame bounds.
            inner: Inner cutout bounds.

        Returns:
            L-shaped Polygon with peg holes.
        """
        if self._mirror:
            # Mirrored: structural on RIGHT
            # Right pillar: full thickness, full height
            vertical_pillar = box(
                outer.x_max - self._thickness_px,
                outer.y_min,
                outer.x_max,
                outer.y_max,
            )

            # Bottom bar: full thickness, from left edge to right pillar
            bottom_bar = box(
                outer.x_min,
                outer.y_max - self._thickness_px,
                outer.x_max - self._thickness_px,
                outer.y_max,
            )

            # Top edge: hairline, from left edge to right pillar
            top_hairline = box(
                outer.x_min,
                outer.y_min,
                outer.x_max - self._thickness_px,
                outer.y_min + HAIRLINE_WIDTH_PX,
            )

            # Left edge: hairline, from top to bottom bar
            side_hairline = box(
                outer.x_min,
                outer.y_min + HAIRLINE_WIDTH_PX,
                outer.x_min + HAIRLINE_WIDTH_PX,
                outer.y_max - self._thickness_px,
            )
        else:
            # Normal: structural on LEFT
            # Left pillar: full thickness, full height
            vertical_pillar = box(
                outer.x_min,
                outer.y_min,
                outer.x_min + self._thickness_px,
                outer.y_max,
            )

            # Bottom bar: full thickness, from left pillar to right edge
            bottom_bar = box(
                outer.x_min + self._thickness_px,
                outer.y_max - self._thickness_px,
                outer.x_max,
                outer.y_max,
            )

            # Top edge: hairline, from left pillar to right edge
            top_hairline = box(
                outer.x_min + self._thickness_px,
                outer.y_min,
                outer.x_max,
                outer.y_min + HAIRLINE_WIDTH_PX,
            )

            # Right edge: hairline, from top to bottom bar
            side_hairline = box(
                outer.x_max - HAIRLINE_WIDTH_PX,
                outer.y_min + HAIRLINE_WIDTH_PX,
                outer.x_max,
                outer.y_max - self._thickness_px,
            )

        # Union all parts
        frame = unary_union([vertical_pillar, bottom_bar, top_hairline, side_hairline])

        # Subtract peg holes
        if self._peg_size_px > 0:
            frame = self._add_peg_holes_to_frame(frame, outer, inner)

        return frame

    def _add_peg_holes_to_frame(
        self, frame: BaseGeometry, outer: Bounds, inner: Bounds
    ) -> Polygon:
        # Vertical edge peg holes: at 25% and 75% down the inner height
        if self._mirror:
            # Pegs on right pillar
            pillar_peg_x = outer.x_max - self._thickness_px / 2
        else:
            # Pegs on left pillar
            pillar_peg_x = outer.x_min + self._thickness_px / 2

        # We use y_max since the frames have different heights
        # Top peg on vertical edge (25% down)
        top_peg_y = inner.y_max - (inner.height * 0.75)
        top_peg_hole = self._create_peg_hole(pillar_peg_x, top_peg_y)

        # Bottom peg on vertical edge (75% down)
        bottom_peg_y = inner.y_max - (inner.height * 0.25)
        bottom_peg_hole = self._create_peg_hole(pillar_peg_x, bottom_peg_y)

        # Center bottom peg (shared between halves for joining)
        center_peg_x = (inner.x_min + inner.x_max) / 2
        center_peg_y = outer.y_max - self._thickness_px / 2
        center_peg_hole = self._create_peg_hole(center_peg_x, center_peg_y)

        frame = frame.difference(top_peg_hole)
        frame = frame.difference(bottom_peg_hole)
        frame = frame.difference(center_peg_hole)
        return frame

    def _calculate_bridge_anchors(self, inner: Bounds) -> list[Point]:
        """Calculate the 4 bridge anchor points.

        Anchors are placed on structural edges:
        - Vertical structural edge: at 10% and 50% down from top
        - Bottom edge: at 10% and 50% across

        Peg holes are at 25%, 75% on vertical and center on bottom,
        so bridges don't conflict.

        Args:
            inner: Inner cutout bounds.

        Returns:
            List of 4 anchor Points.
        """
        h = inner.height
        w = inner.width

        if self._mirror:
            # Mirrored: bridges anchor to right edge
            return [
                # Right side - 2 bridges
                Point(inner.x_max, inner.y_min + h * 0.10),  # 10% down
                Point(inner.x_max, inner.y_min + h * 0.50),  # 50% down
                # Bottom side - 2 bridges (offset from center peg)
                Point(inner.x_min + w * 0.25, inner.y_max),  # 25% across
                Point(inner.x_min + w * 0.75, inner.y_max),  # 75% across
            ]
        else:
            # Normal: bridges anchor to left edge
            return [
                # Left side - 2 bridges
                Point(inner.x_min, inner.y_min + h * 0.10),  # 10% down
                Point(inner.x_min, inner.y_min + h * 0.50),  # 50% down
                # Bottom side - 2 bridges (offset from center peg)
                Point(inner.x_min + w * 0.25, inner.y_max),  # 25% across
                Point(inner.x_min + w * 0.75, inner.y_max),  # 75% across
            ]

    def _create_peg_hole(self, cx: float, cy: float) -> Polygon:
        """Create a square peg hole centered at the given coordinates.

        Args:
            cx: Center X coordinate.
            cy: Center Y coordinate.

        Returns:
            Square Polygon for the peg hole.
        """
        half = self._peg_size_px / 2
        return box(cx - half, cy - half, cx + half, cy + half)

    def _calculate_frame_bounds(
        self,
        global_bounds: Bounds,
        slice_bounds: Bounds,
        canvas_width: int,
        canvas_height: int,
        static_padding_px: float,
        svg_edge_inset_px: float,
        kerf_px: float,
    ) -> tuple[Bounds, Bounds]:
        """Calculate outer and inner bounds for the alignment frame.

        The frame uses:
        - Global bounds for X (width) to ensure alignment across slices
        - Per-slice bounds for Y top (height) to minimize material
        - Global bounds for Y bottom to maintain alignment

        For mirrored frames, left/right structural sides are swapped.

        Args:
            global_bounds: Global content bounds across all slices.
            slice_bounds: Per-slice content bounds.
            canvas_width: Canvas width in pixels.
            canvas_height: Canvas height in pixels.
            static_padding_px: Static padding between content and frame.
            svg_edge_inset_px: Inset from SVG edges.
            kerf_px: Kerf compensation in pixels.

        Returns:
            Tuple of (outer_bounds, inner_bounds) for the frame.
        """
        # Padding for structural sides (vertical pillar, bottom bar)
        # These need static_padding to keep content away from the thick frame
        padding_structural = self._thickness_px + static_padding_px + (kerf_px / 2)

        # Padding for hairline sides (non-structural vertical, top)
        # Only really need about 3 laser beams worth of separation
        padding_hairline = HAIRLINE_WIDTH_PX + (kerf_px * 3)

        if self._mirror:
            # Mirrored: structural on RIGHT
            # Left (x_min): hairline
            outer_x_min = max(svg_edge_inset_px, global_bounds.x_min - padding_hairline)
            # Right (x_max): structural
            outer_x_max = min(
                canvas_width - svg_edge_inset_px,
                global_bounds.x_max + padding_structural,
            )
        else:
            # Normal: structural on LEFT
            # Left (x_min): structural
            outer_x_min = max(
                svg_edge_inset_px, global_bounds.x_min - padding_structural
            )
            # Right (x_max): hairline
            outer_x_max = min(
                canvas_width - svg_edge_inset_px, global_bounds.x_max + padding_hairline
            )

        # Bottom (y_max): always structural
        outer_y_max = min(
            canvas_height - svg_edge_inset_px, global_bounds.y_max + padding_structural
        )
        # Top (y_min): always hairline - varies per slice to minimize material
        outer_y_min = max(svg_edge_inset_px, slice_bounds.y_min - padding_hairline)

        outer_bounds = Bounds(
            x_min=outer_x_min,
            y_min=outer_y_min,
            x_max=outer_x_max,
            y_max=outer_y_max,
        )

        # Inner bounds = outer bounds inset by frame thickness per side
        if self._mirror:
            # Mirrored: thick on right, hairline on left
            inner_x_min = outer_x_min + HAIRLINE_WIDTH_PX  # left: hairline
            inner_x_max = outer_x_max - self._thickness_px  # right: structural
        else:
            # Normal: thick on left, hairline on right
            inner_x_min = outer_x_min + self._thickness_px  # left: structural
            inner_x_max = outer_x_max - HAIRLINE_WIDTH_PX  # right: hairline

        inner_bounds = Bounds(
            x_min=inner_x_min,
            y_min=outer_y_min + HAIRLINE_WIDTH_PX,  # top: hairline
            x_max=inner_x_max,
            y_max=outer_y_max - self._thickness_px,  # bottom: structural
        )

        return outer_bounds, inner_bounds
