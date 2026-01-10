"""Bounding box types and calculations for SVG generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from relief_slicer.svg.frame_config import FrameConfig


@dataclass(frozen=True)
class Bounds:
    """
    Axis-aligned bounding box in pixels.

    Stores bounds as (x_min, y_min, x_max, y_max) point-based format.

    Attributes:
        x_min: Left edge X coordinate.
        y_min: Top edge Y coordinate.
        x_max: Right edge X coordinate.
        y_max: Bottom edge Y coordinate.
    """

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @property
    def width(self) -> float:
        """Width of the bounding box."""
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        """Height of the bounding box."""
        return self.y_max - self.y_min


class BoundsCalculator:
    """Calculates outer and inner bounds for alignment frames.
    
    This extracts the bounds calculation logic from AlignmentFrame,
    making it testable and reusable.
    
    The frame uses:
    - Global bounds for X (width) to ensure alignment across slices
    - Per-slice bounds for Y top (height) to minimize material
    - Global bounds for Y bottom to maintain alignment
    
    Example:
        >>> calc = BoundsCalculator(frame_config, mirror=False)
        >>> outer, inner = calc.calculate(
        ...     global_bounds, slice_bounds,
        ...     canvas_width=2048, canvas_height=2048
        ... )
    """
    
    def __init__(self, config: FrameConfig, mirror: bool = False) -> None:
        """Initialize the bounds calculator.
        
        Args:
            config: FrameConfig with pre-calculated pixel values.
            mirror: If True, structural side is on right instead of left.
        """
        self._config = config
        self._mirror = mirror
    
    def calculate(
        self,
        global_bounds: Bounds,
        slice_bounds: Bounds,
        canvas_width: int,
        canvas_height: int,
    ) -> tuple[Bounds, Bounds]:
        """Calculate outer and inner bounds for the alignment frame.
        
        Args:
            global_bounds: Global content bounds across all slices.
            slice_bounds: Per-slice content bounds.
            canvas_width: Canvas width in pixels.
            canvas_height: Canvas height in pixels.
            
        Returns:
            Tuple of (outer_bounds, inner_bounds) for the frame.
        """
        c = self._config
        
        # Padding for structural sides (vertical pillar, bottom bar)
        # These need static_padding to keep content away from the thick frame
        padding_structural = c.frame_thickness_px + c.static_padding_px + (c.kerf_px / 2)
        
        # Padding for hairline sides (non-structural vertical, top)
        # Only really need about 3 laser beams worth of separation
        padding_hairline = c.hairline_width_px + (c.kerf_px * 3)
        
        if self._mirror:
            # Mirrored: structural on RIGHT
            outer_x_min = max(c.svg_edge_inset_px, global_bounds.x_min - padding_hairline)
            outer_x_max = min(
                canvas_width - c.svg_edge_inset_px,
                global_bounds.x_max + padding_structural,
            )
        else:
            # Normal: structural on LEFT
            outer_x_min = max(
                c.svg_edge_inset_px, global_bounds.x_min - padding_structural
            )
            outer_x_max = min(
                canvas_width - c.svg_edge_inset_px, global_bounds.x_max + padding_hairline
            )
        
        # Bottom (y_max): always structural
        outer_y_max = min(
            canvas_height - c.svg_edge_inset_px, global_bounds.y_max + padding_structural
        )
        # Top (y_min): always hairline - varies per slice to minimize material
        outer_y_min = max(c.svg_edge_inset_px, slice_bounds.y_min - padding_hairline)
        
        outer_bounds = Bounds(
            x_min=outer_x_min,
            y_min=outer_y_min,
            x_max=outer_x_max,
            y_max=outer_y_max,
        )
        
        # Inner bounds = outer bounds inset by frame thickness per side
        if self._mirror:
            # Mirrored: thick on right, hairline on left
            inner_x_min = outer_x_min + c.hairline_width_px
            inner_x_max = outer_x_max - c.frame_thickness_px
        else:
            # Normal: thick on left, hairline on right
            inner_x_min = outer_x_min + c.frame_thickness_px
            inner_x_max = outer_x_max - c.hairline_width_px
        
        inner_bounds = Bounds(
            x_min=inner_x_min,
            y_min=outer_y_min + c.hairline_width_px,
            x_max=inner_x_max,
            y_max=outer_y_max - c.frame_thickness_px,
        )
        
        return outer_bounds, inner_bounds
