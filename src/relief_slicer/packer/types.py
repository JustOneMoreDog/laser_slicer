"""
Data types for the packer module.

These dataclasses hold all the information needed to pack slices
into material sheets and generate final SVG outputs.
"""

from __future__ import annotations

from dataclasses import dataclass

from relief_slicer.svg.types import FramedSlice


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
