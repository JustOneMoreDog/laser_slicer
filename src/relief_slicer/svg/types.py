"""Canvas dimension types for SVG generation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Bounds:
    """
    Axis-aligned bounding box in pixels.

    Stores bounds as (x_min, y_min, x_max, y_max) point-based format.
    Provides properties for width/height and conversion to rect format.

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

    def as_rect(self) -> tuple[float, float, float, float]:
        """Return as (x_min, y_min, width, height) rect format."""
        return (self.x_min, self.y_min, self.width, self.height)

    def as_points(self) -> tuple[float, float, float, float]:
        """Return as (x_min, y_min, x_max, y_max) points format."""
        return (self.x_min, self.y_min, self.x_max, self.y_max)

    @classmethod
    def from_rect(cls, x: float, y: float, width: float, height: float) -> "Bounds":
        """Create Bounds from (x, y, width, height) rect format."""
        return cls(x_min=x, y_min=y, x_max=x + width, y_max=y + height)

    def with_y_min(self, y_min: float) -> "Bounds":
        """Return new Bounds with modified y_min (for per-slice height)."""
        return Bounds(self.x_min, y_min, self.x_max, self.y_max)


@dataclass(frozen=True)
class CanvasDimensions:
    """
    Canvas dimensions in both pixels and derived measurements.

    Attributes:
        width_px: Canvas width in pixels.
        height_px: Canvas height in pixels.
        pixel_per_mm: Conversion ratio from millimeters to pixels.
    """

    width_px: int
    height_px: int
    pixel_per_mm: float


@dataclass
class FramedSlice:
    """
    Complete slice data with frame bounds - single source of truth.

    Contains all information needed for packing and sheet building,
    with bounds derived from AlignmentFrame calculations.

    Attributes:
        index: Zero-based index of this slice.
        outer_bounds: Frame outer edge bounds in pixels.
        content_bounds: Actual content bounding box in pixels.
        framed_width_mm: Total width including frame in millimeters.
        framed_height_mm: Total height including frame in millimeters.
        content_width_mm: Width of content area in millimeters.
        content_height_mm: Height of content area in millimeters.
        png_base64: Depth map as base64-encoded PNG string.
        cut_paths: SVG path 'd' strings for cutting.
        detail_paths: SVG path 'd' strings for scoring.
    """

    index: int
    outer_bounds: Bounds
    content_bounds: Bounds
    framed_width_mm: float
    framed_height_mm: float
    content_width_mm: float
    content_height_mm: float
    png_base64: str
    cut_paths: list[str]
    detail_paths: list[str]
