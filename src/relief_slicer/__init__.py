"""
relief_slicer - A tool for slicing 3D meshes into layers for laser relief engraving.

This package provides functionality to:
- Load and orient 3D mesh files (STL)
- Slice meshes into layers along a specified axis
- Generate SVG outputs for laser cutting/engraving
- Create depth maps for relief carving
- Pack slices efficiently onto material sheets

Example:
    >>> from relief_slicer.slicer import get_slicer, CameraSettings
    >>> slicer = get_slicer("split-half")
    >>> slicer.load_mesh("model.stl")
    >>> for mesh_slice in slicer.generate_slices(slice_thickness=2.0):
    ...     process_slice(mesh_slice)
"""

from relief_slicer.config import SlicerSettings, SvgSettings
from relief_slicer.packer import (
    FramedSlice,
    PackedSheet,
    PackedSlice,
    SlicePacker,
    build_sheet_svg,
    save_sheet_svg,
)
from relief_slicer.pipeline import (
    DepthResult,
    PipelineContext,
    run_pipeline,
)
from relief_slicer.render_context import DepthMapResult, RenderContext
from relief_slicer.slicer import (
    CameraSettings,
    MeshSlice,
    MeshSlicer,
    RightToLeftSlicer,
    SplitHalfSlicer,
    get_slicer,
    list_strategies,
)
from relief_slicer.svg import SvgGenerator
from relief_slicer.svg.types import Bounds

__version__ = "0.1.0"

__all__ = [
    # Data Types
    "Bounds",
    "CameraSettings",
    "DepthMapResult",
    "DepthResult",
    "MeshSlice",
    "FramedSlice",
    "PackedSheet",
    "PackedSlice",
    "PipelineContext",
    "RenderContext",
    "SlicerSettings",
    "SvgSettings",  # Alias for backwards compatibility
    # Slicer Classes
    "MeshSlicer",
    "RightToLeftSlicer",
    "SplitHalfSlicer",
    # Slicer Factory
    "get_slicer",
    "list_strategies",
    # Packer Components
    "SlicePacker",
    "build_sheet_svg",
    "save_sheet_svg",
    # Pipeline
    "run_pipeline",
    # SVG Components
    "SvgGenerator",
]
