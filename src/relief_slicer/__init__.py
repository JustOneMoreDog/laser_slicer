"""
relief_slicer - A tool for slicing 3D meshes into layers for laser relief engraving.

This package provides functionality to:
- Load and orient 3D mesh files (STL)
- Slice meshes into layers along a specified axis
- Generate SVG outputs for laser cutting/engraving
- Create depth maps for relief carving

Example:
    >>> from relief_slicer import MeshSlicer, CameraSettings
    >>> slicer = MeshSlicer()
    >>> slicer.load_mesh("model.stl")
    >>> slicer.orient_mesh()
    >>> for slice_data in slicer.generate_slices(slice_thickness=2.0):
    ...     process_slice(slice_data)
"""

from relief_slicer.config import SvgSettings
from relief_slicer.depth_map import DepthMapRenderer
from relief_slicer.dtypes import (
    CameraSettings,
    CanvasDimensions,
    MeshSlice,
    SlicingBounds,
)
from relief_slicer.merger import ArtifactMerger
from relief_slicer.slicer import (
    CameraSettingsCalculator,
    MeshLoader,
    MeshOrientationStrategy,
    MeshSlicer,
    SideProfileOrientation,
    StlMeshLoader,
)
from relief_slicer.svg import MeshToSvgConverter

__version__ = "0.1.0"

__all__ = [
    # Data Types
    "CameraSettings",
    "CanvasDimensions",
    "MeshSlice",
    "SlicingBounds",
    "SvgSettings",
    # Interfaces (ABCs)
    "MeshLoader",
    "MeshOrientationStrategy",
    # Concrete Implementations
    "ArtifactMerger",
    "CameraSettingsCalculator",
    "DepthMapRenderer",
    "MeshSlicer",
    "MeshToSvgConverter",
    "SideProfileOrientation",
    "StlMeshLoader",
]
