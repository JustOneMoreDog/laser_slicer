"""
Configuration types for SVG generation.

This module contains dataclasses for configuring the SVG generation
process, including bridge and tab dimensions.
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
        alignment_tab_thickness_mm: Width of alignment tabs that extend
            to the canvas edge. Default 1.25mm.
        tab_overlap_mm: How far tabs overlap into the geometry to ensure
            a solid connection. Default 0.25mm.
        min_polygon_area_px: Minimum polygon area in pixels squared to
            be considered valid (filters noise). Default 20.0.
        bridge_overlap_px: How far bridge endpoints extend past the
            geometry edges for solid connections. Default 3 pixels.
        stroke_width: SVG stroke width for paths. Default "0.5".
        scan_step_mm: Step size when scanning for tab locations.
            Default 0.5mm.
    """

    bridge_thickness_mm: float = 0.25
    alignment_tab_thickness_mm: float = 1.25
    tab_overlap_mm: float = 0.25
    min_polygon_area_px: float = 20.0
    bridge_overlap_px: float = 3.0
    stroke_width: str = "0.5"
    scan_step_mm: float = 0.5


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
