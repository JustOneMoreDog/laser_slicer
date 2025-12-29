"""
Shared data models (DTOs) for the laser_slicer package.

This module contains immutable dataclasses used to pass structured data
between components. Using dataclasses instead of raw dicts or tuples
provides type safety and self-documenting code.
"""

from relief_slicer.models.types import (
    CameraSettings,
    MeshSlice,
    SlicingBounds,
)

__all__ = [
    "CameraSettings",
    "MeshSlice",
    "SlicingBounds",
]
