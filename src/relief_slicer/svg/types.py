"""
Configuration types for SVG generation.

This module contains dataclasses for configuring the SVG generation
process, including bridge and frame dimensions.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SvgConfig:
    """
    Configuration for SVG generation dimensions and styling.

    All measurements in millimeters are converted to pixels using
    the pixel_per_mm ratio during SVG generation.

    Attributes:
        bridge_thickness_mm: Width of bridges connecting disconnected
            islands in the cutout. Default 0.25mm.
        border_frame_thickness_mm: Width of the U-shaped border frame
            used for alignment. Default 2.0mm.
        min_polygon_area_px: Minimum polygon area in pixels squared to
            be considered valid (filters noise). Default 20.0.
        bridge_overlap_px: How far bridge endpoints extend past the
            geometry edges for solid connections. Default 3 pixels.
        kerf_mm: Laser beam width in mm. The cut path is expanded by
            kerf/2 to compensate for material removed by the laser.
            Default 0.30mm.
        stroke_width: SVG stroke width for paths. Default 1.0.
    """

    bridge_thickness_mm: float = 1.25
    border_frame_thickness_mm: float = 2.0
    min_polygon_area_px: float = 100.0
    bridge_overlap_px: float = 5.0
    kerf_mm: float = 0.30
    stroke_width: str = "0.5"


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

    @property
    def bridge_thickness_px(self) -> float:
        """Bridge thickness converted to pixels (using default config)."""
        return SvgConfig().bridge_thickness_mm * self.pixel_per_mm

    @property
    def alignment_tab_thickness_px(self) -> float:
        """Alignment tab thickness converted to pixels (using default config)."""
        return SvgConfig().alignment_tab_thickness_mm * self.pixel_per_mm

    @property
    def tab_overlap_px(self) -> float:
        """Tab overlap converted to pixels (using default config)."""
        return SvgConfig().tab_overlap_mm * self.pixel_per_mm
