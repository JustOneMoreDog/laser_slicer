"""
Data types for the packer module.

These dataclasses hold all the information needed to pack slices
into material sheets and generate final SVG outputs.
"""

from __future__ import annotations

from dataclasses import dataclass

from relief_slicer.svg.bounds import Bounds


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


@dataclass
class PackedSlice:
    """
    A slice positioned within a sheet.

    Attributes:
        slice_data: The framed slice's data.
        x_mm: X position on the sheet in millimeters.
        y_mm: Y position on the sheet in millimeters.
    """

    slice_data: FramedSlice
    x_mm: float
    y_mm: float


@dataclass
class PackedSheet:
    """
    A single output sheet containing positioned slices.

    Attributes:
        bin_index: Zero-based index of this sheet/bin.
        slices: List of positioned slices on this sheet.
    """

    bin_index: int
    slices: list[PackedSlice]
