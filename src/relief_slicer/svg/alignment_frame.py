"""Alignment frame generation for laser cutting.

This module provides the AlignmentFrame class for creating L-shaped
frames that hold slice content in place during laser cutting.
"""

from __future__ import annotations

from shapely.geometry import Point, Polygon, box
from shapely.ops import nearest_points, unary_union

from relief_slicer.svg.bridges import BridgeCreator
from relief_slicer.svg.types import Bounds


# Width of the hairline edges (top and right) in pixels
# These are thin enough to cut through but create a closed shape
HAIRLINE_WIDTH_PX = 5


class AlignmentFrame:
    """Creates L-shaped alignment frames and connects them to slice content.

    The L-shaped frame has:
    - Full thickness left pillar and bottom bar for structural support
    - Hairline (5px) top and right edges for clean separation
    - Peg holes at 3/4 positions for alignment
    - Bridge anchors at 1/4 and 1/2 positions on left and bottom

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
    ) -> Polygon:
        """Create an L-shaped alignment frame.

        The frame structure:
        - Left pillar: Full thickness, full height
        - Bottom bar: Full thickness, full width
        - Top edge: Hairline (5px), connects left pillar to right edge
        - Right edge: Hairline (5px), connects top to bottom bar
        - Peg holes: 3/4 down left side, 3/4 across bottom

        Also stores bridge anchor points at 1/4 and 1/2 on left and bottom.
        Stores outer_bounds and inner_bounds for later access.

        Args:
            global_bounds: Global content bounds across all slices (for X alignment).
            slice_bounds: Per-slice content bounds (for Y top).
            canvas_width: Canvas width in pixels.
            canvas_height: Canvas height in pixels.
            static_padding_px: Padding between content and frame inner edge.
            svg_edge_inset_px: Inset from SVG canvas edges.
            kerf_px: Kerf compensation in pixels.

        Returns:
            L-shaped Polygon with peg holes cut out.
        """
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
        1. Left pillar (full thickness)
        2. Bottom bar (full thickness)
        3. Top edge (hairline)
        4. Right edge (hairline)

        Then peg holes are subtracted.

        Args:
            outer: Outer frame bounds.
            inner: Inner cutout bounds.

        Returns:
            L-shaped Polygon with peg holes.
        """
        # Left pillar: full thickness, full height
        left_pillar = box(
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
        right_hairline = box(
            outer.x_max - HAIRLINE_WIDTH_PX,
            outer.y_min + HAIRLINE_WIDTH_PX,
            outer.x_max,
            outer.y_max - self._thickness_px,
        )

        # Union all parts
        frame = unary_union([left_pillar, bottom_bar, top_hairline, right_hairline])

        # Subtract peg holes
        if self._peg_size_px > 0:
            # Left side peg hole: 3/4 down
            left_peg_x = outer.x_min + self._thickness_px / 2
            left_peg_y = inner.y_min + inner.height * 0.80
            left_hole = self._create_peg_hole(left_peg_x, left_peg_y)

            # Bottom peg hole: 3/4 across
            bottom_peg_x = inner.x_min + inner.width * 0.80
            bottom_peg_y = outer.y_max - self._thickness_px / 2
            bottom_hole = self._create_peg_hole(bottom_peg_x, bottom_peg_y)

            frame = frame.difference(left_hole).difference(bottom_hole)

        return frame

    def _calculate_bridge_anchors(self, inner: Bounds) -> list[Point]:
        """Calculate the 4 bridge anchor points.

        Anchors are placed at:
        - Left edge: 1/4 and 1/2 down from top
        - Bottom edge: 1/4 and 1/2 across from left

        This creates the pattern: 1/4 bridge, 1/2 bridge, 3/4 peg hole

        Args:
            inner: Inner cutout bounds.

        Returns:
            List of 4 anchor Points.
        """
        h = inner.height
        w = inner.width

        return [
            # Left side - 2 bridges
            Point(inner.x_min, inner.y_min + h * 0.10),  # 1/10 down
            Point(inner.x_min, inner.y_min + h * 0.60),  # 1/2 down
            # Bottom side - 2 bridges
            Point(inner.x_min + w * 0.10, inner.y_max),  # 1/4 across
            Point(inner.x_min + w * 0.60, inner.y_max),  # 1/2 across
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
        # Padding for structural sides (left pillar, bottom bar)
        # These need static_padding to keep content away from the thick frame
        padding_structural = self._thickness_px + static_padding_px + (kerf_px / 2)

        # Padding for hairline sides (top, right)
        # Only really need about 3 laser beams worth of separation
        padding_hairline = HAIRLINE_WIDTH_PX + (kerf_px * 3)

        # Calculate outer frame bounds
        # Left (x_min): structural - uses global bounds for X alignment
        outer_x_min = max(svg_edge_inset_px, global_bounds.x_min - padding_structural)
        # Right (x_max): hairline - uses global bounds for X alignment
        outer_x_max = min(
            canvas_width - svg_edge_inset_px, global_bounds.x_max + padding_hairline
        )
        # Bottom (y_max): structural - uses global bounds for Y alignment
        outer_y_max = min(
            canvas_height - svg_edge_inset_px, global_bounds.y_max + padding_structural
        )
        # Top (y_min): hairline - varies per slice to minimize material
        outer_y_min = max(svg_edge_inset_px, slice_bounds.y_min - padding_hairline)

        outer_bounds = Bounds(
            x_min=outer_x_min,
            y_min=outer_y_min,
            x_max=outer_x_max,
            y_max=outer_y_max,
        )

        # Inner bounds = outer bounds inset by frame thickness per side
        # Left/bottom: full thickness, top/right: hairline
        inner_bounds = Bounds(
            x_min=outer_x_min + self._thickness_px,  # left: structural
            y_min=outer_y_min + HAIRLINE_WIDTH_PX,  # top: hairline
            x_max=outer_x_max - HAIRLINE_WIDTH_PX,  # right: hairline
            y_max=outer_y_max - self._thickness_px,  # bottom: structural
        )

        return outer_bounds, inner_bounds
