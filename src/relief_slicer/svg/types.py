"""Canvas dimension types for SVG generation."""

from __future__ import annotations

from dataclasses import dataclass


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
