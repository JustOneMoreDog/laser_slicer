"""
Packer module for 2D bin packing of relief slices.

This module provides functionality to arrange slices efficiently
on material sheets using 2D bin packing algorithms.
"""

from relief_slicer.packer.packer import SlicePacker
from relief_slicer.packer.sheet_builder import build_sheet_svg, save_sheet_svg
from relief_slicer.packer.types import PackedSheet, PackedSlice
from relief_slicer.svg.types import FramedSlice

__all__ = [
    "FramedSlice",
    "PackedSlice",
    "PackedSheet",
    "SlicePacker",
    "build_sheet_svg",
    "save_sheet_svg",
]
