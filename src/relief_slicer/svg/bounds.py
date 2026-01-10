"""Bounding box types for SVG generation."""

from __future__ import annotations

from dataclasses import dataclass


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
