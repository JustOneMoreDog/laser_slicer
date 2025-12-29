"""
Core data types for the laser_slicer package.

These dataclasses serve as Data Transfer Objects (DTOs) providing
structured, type-safe containers for passing data between components.
All types are immutable (frozen) to prevent accidental modification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pyvista as pv

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass(frozen=True)
class SlicingBounds:
    """
    Immutable representation of the slicing axis boundaries.

    Attributes:
        y_min: The minimum Y-coordinate of the mesh bounds.
        y_max: The maximum Y-coordinate of the mesh bounds.
        total_depth: The total depth along the Y-axis (y_max - y_min).
    """

    y_min: float
    y_max: float
    total_depth: float


@dataclass(frozen=True)
class CameraSettings:
    """
    Immutable camera configuration for consistent SVG rendering.

    These settings ensure all slices are rendered with identical viewport
    dimensions, allowing proper alignment when merged.

    Attributes:
        width_mm: The viewport width in millimeters.
        height_mm: The viewport height in millimeters.
        parallel_scale: VTK parallel projection scale (half the view height).
        center: The 3D center point of the mesh.
    """

    width_mm: float
    height_mm: float
    parallel_scale: float
    center: NDArray[np.floating]


@dataclass(frozen=True)
class MeshSlice:
    """
    Represents a single slice extracted from the mesh.

    Attributes:
        index: The zero-based index of this slice in the sequence.
        geometry: The PyVista PolyData geometry for this slice.
    """

    index: int
    geometry: pv.PolyData
