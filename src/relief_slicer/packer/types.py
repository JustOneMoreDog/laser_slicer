"""
Data types for the packer module.

These dataclasses hold all the information needed to pack slices
into material sheets and generate final SVG outputs.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SliceData:
    """
    All data needed to render a single slice in the final SVG.

    This contains the in-memory representation of a slice's artifacts,
    avoiding the need for intermediate file I/O.

    Attributes:
        index: Zero-based index of this slice.
        content_width_mm: Width of the content area in millimeters.
        content_height_mm: Height of the content area in millimeters.
        framed_width_mm: Total width including border frame in millimeters.
        framed_height_mm: Total height including border frame in millimeters.
        png_base64: Depth map as base64-encoded PNG string.
        cut_paths: List of SVG path 'd' attribute strings for cutting.
        detail_paths: List of SVG path 'd' attribute strings for scoring.
        content_bounds_px: (x_min, y_min, width, height) content bounds in pixels.
        frame_bounds_px: (x_min, y_min, width, height) frame bounds in pixels.
    """

    index: int
    content_width_mm: float
    content_height_mm: float
    framed_width_mm: float
    framed_height_mm: float
    png_base64: str
    cut_paths: list[str]
    detail_paths: list[str]
    content_bounds_px: tuple[float, float, float, float]  # x_min, y_min, width, height
    frame_bounds_px: tuple[float, float, float, float]  # x_min, y_min, width, height


@dataclass
class PackedSlice:
    """
    A slice positioned within a sheet.

    Attributes:
        slice_data: The slice's data.
        x_mm: X position on the sheet in millimeters.
        y_mm: Y position on the sheet in millimeters.
    """

    slice_data: SliceData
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
