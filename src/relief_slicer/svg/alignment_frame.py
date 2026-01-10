"""Alignment frame generation for laser cutting.

This module provides the AlignmentFrame class for creating L-shaped
frames that hold slice content in place during laser cutting.
"""

from __future__ import annotations

from shapely.geometry.base import BaseGeometry
from shapely.geometry import Point, Polygon, box
from shapely.ops import nearest_points, unary_union

from relief_slicer.svg.bridges import BridgeCreator
from relief_slicer.svg.bounds import Bounds, BoundsCalculator
from relief_slicer.svg.frame_config import FrameConfig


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
        >>> frame = AlignmentFrame(config)
        >>> frame.create_l_frame(
        ...     global_bounds, slice_bounds,
        ...     canvas_width=2048, canvas_height=2048,
        ...     mirror=False,  # or True for right-half slices
        ... )
        >>> unified = frame.connect_frame_to_slice(slice_body)
    """

    def __init__(self, config: FrameConfig) -> None:
        """Initialize the alignment frame builder.

        Args:
            config: FrameConfig with pre-calculated pixel values.
        """
        self._config = config
        self._bridge = BridgeCreator(config.bridge_thickness_px, config.bridge_overlap_px)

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
        - 2 on the vertical structural edge (configurable via peg_position_ratio)
        - 1 at bottom center (shared between halves for joining)

        Args:
            global_bounds: Global content bounds across all slices (for X alignment).
            slice_bounds: Per-slice content bounds (for Y top).
            canvas_width: Canvas width in pixels.
            canvas_height: Canvas height in pixels.
            mirror: If True, flip the L-frame (structural on right instead of left).

        Returns:
            L-shaped Polygon with peg holes cut out.
        """
        self._mirror = mirror
        
        # Use BoundsCalculator for consistent bounds calculation
        calc = BoundsCalculator(self._config, mirror=mirror)
        self._outer_bounds, self._inner_bounds = calc.calculate(
            global_bounds=global_bounds,
            slice_bounds=slice_bounds,
            canvas_width=canvas_width,
            canvas_height=canvas_height,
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
        - 2 on the vertical structural edge (configurable via peg_position_ratio)
        - 1 at bottom center (for joining halves)

        Args:
            outer: Outer frame bounds.
            inner: Inner cutout bounds.

        Returns:
            L-shaped Polygon with peg holes.
        """
        thickness = self._config.frame_thickness_px
        hairline = self._config.hairline_width_px
        
        if self._mirror:
            # Mirrored: structural on RIGHT
            # Right pillar: full thickness, full height
            vertical_pillar = box(
                outer.x_max - thickness,
                outer.y_min,
                outer.x_max,
                outer.y_max,
            )

            # Bottom bar: full thickness, from left edge to right pillar
            bottom_bar = box(
                outer.x_min,
                outer.y_max - thickness,
                outer.x_max - thickness,
                outer.y_max,
            )

            # Top edge: hairline, from left edge to right pillar
            top_hairline = box(
                outer.x_min,
                outer.y_min,
                outer.x_max - thickness,
                outer.y_min + hairline,
            )

            # Left edge: hairline, from top to bottom bar
            side_hairline = box(
                outer.x_min,
                outer.y_min + hairline,
                outer.x_min + hairline,
                outer.y_max - thickness,
            )
        else:
            # Normal: structural on LEFT
            # Left pillar: full thickness, full height
            vertical_pillar = box(
                outer.x_min,
                outer.y_min,
                outer.x_min + thickness,
                outer.y_max,
            )

            # Bottom bar: full thickness, from left pillar to right edge
            bottom_bar = box(
                outer.x_min + thickness,
                outer.y_max - thickness,
                outer.x_max,
                outer.y_max,
            )

            # Top edge: hairline, from left pillar to right edge
            top_hairline = box(
                outer.x_min + thickness,
                outer.y_min,
                outer.x_max,
                outer.y_min + hairline,
            )

            # Right edge: hairline, from top to bottom bar
            side_hairline = box(
                outer.x_max - hairline,
                outer.y_min + hairline,
                outer.x_max,
                outer.y_max - thickness,
            )

        # Union all parts
        frame = unary_union([vertical_pillar, bottom_bar, top_hairline, side_hairline])

        # Subtract peg holes
        if self._config.peg_hole_size_px > 0:
            frame = self._add_peg_holes_to_frame(frame, outer, inner)

        return frame

    def _add_peg_holes_to_frame(
        self, frame: BaseGeometry, outer: Bounds, inner: Bounds
    ) -> Polygon:
        """Add peg holes to the frame.
        
        Peg hole positions are configured via peg_position_ratio (0.0-1.0).
        - 2 pegs on vertical edge at (1 - ratio) and ratio positions
        - 1 center peg on bottom edge (shared for joining halves)
        """
        thickness = self._config.frame_thickness_px
        peg_ratio = self._config.peg_position_ratio
        
        # Vertical edge peg holes
        if self._mirror:
            # Pegs on right pillar
            pillar_peg_x = outer.x_max - thickness / 2
        else:
            # Pegs on left pillar
            pillar_peg_x = outer.x_min + thickness / 2

        # We use y_max since the frames have different heights
        # Top peg on vertical edge (at 1 - peg_position_ratio)
        top_peg_y = inner.y_max - (inner.height * peg_ratio)
        top_peg_hole = self._create_peg_hole(pillar_peg_x, top_peg_y)

        # Bottom peg on vertical edge (at 1 - peg_ratio position from bottom)
        bottom_peg_y = inner.y_max - (inner.height * (1.0 - peg_ratio))
        bottom_peg_hole = self._create_peg_hole(pillar_peg_x, bottom_peg_y)

        # Center bottom peg (shared between halves for joining)
        center_peg_x = (inner.x_min + inner.x_max) / 2
        center_peg_y = outer.y_max - thickness / 2
        center_peg_hole = self._create_peg_hole(center_peg_x, center_peg_y)

        frame = frame.difference(top_peg_hole)
        frame = frame.difference(bottom_peg_hole)
        frame = frame.difference(center_peg_hole)
        return frame

    def _calculate_bridge_anchors(self, inner: Bounds) -> list[Point]:
        """Calculate the 4 bridge anchor points.

        Anchors are placed on structural edges using bridge_position_ratios
        from config. Bottom edge bridges are offset from center peg.

        Args:
            inner: Inner cutout bounds.

        Returns:
            List of 4 anchor Points.
        """
        h = inner.height
        w = inner.width
        
        # Get bridge position ratios from config
        br1, br2 = self._config.bridge_position_ratios

        if self._mirror:
            # Mirrored: bridges anchor to right edge
            return [
                # Right side - 2 bridges at configured ratios
                Point(inner.x_max, inner.y_min + h * br1),
                Point(inner.x_max, inner.y_min + h * br2),
                # Bottom side - 2 bridges (offset from center peg)
                Point(inner.x_min + w * 0.25, inner.y_max),
                Point(inner.x_min + w * 0.75, inner.y_max),
            ]
        else:
            # Normal: bridges anchor to left edge
            return [
                # Left side - 2 bridges at configured ratios
                Point(inner.x_min, inner.y_min + h * br1),
                Point(inner.x_min, inner.y_min + h * br2),
                # Bottom side - 2 bridges (offset from center peg)
                Point(inner.x_min + w * 0.25, inner.y_max),
                Point(inner.x_min + w * 0.75, inner.y_max),
            ]

    def _create_peg_hole(self, cx: float, cy: float) -> Polygon:
        """Create a square peg hole centered at the given coordinates.

        Args:
            cx: Center X coordinate.
            cy: Center Y coordinate.

        Returns:
            Square Polygon for the peg hole.
        """
        half = self._config.peg_hole_size_px / 2
        return box(cx - half, cy - half, cx + half, cy + half)
