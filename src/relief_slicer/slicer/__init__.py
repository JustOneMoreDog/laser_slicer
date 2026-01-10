"""
Slicer module - mesh loading, orientation, and slicing strategies.

This module provides functionality to slice 3D meshes into layers for
laser relief engraving. Two slicing strategies are available:

- SplitHalfSlicer: Splits mesh in half and slices each half from exterior
  to center for maximum detail (recommended for relief engraving)
- RightToLeftSlicer: Simple sequential slicing along the Y-axis

Example:
    >>> from relief_slicer.slicer import get_slicer
    >>> slicer = get_slicer("split-half")
    >>> slicer.load_mesh("model.stl")
    >>> for mesh_slice in slicer.generate_slices(slice_thickness=2.5):
    ...     process_slice(mesh_slice)
"""

from relief_slicer.slicer.base import CameraSettings, MeshSlice, MeshSlicer, SliceHalf
from relief_slicer.slicer.right_to_left import RightToLeftSlicer
from relief_slicer.slicer.split_half import SplitHalfSlicer

# Strategy name to class mapping
_STRATEGIES: dict[str, type[MeshSlicer]] = {
    "split-half": SplitHalfSlicer,
    "right-to-left": RightToLeftSlicer,
}


def get_slicer(
    strategy: str = "split-half",
    camera_margin: float = MeshSlicer.DEFAULT_CAMERA_MARGIN,
    full_depth_slices: list[int] | None = None,
) -> MeshSlicer:
    """
    Factory function to get a slicer by strategy name.

    Args:
        strategy: The slicing strategy to use. Available options:
                  - "split-half": Split mesh in half, slice each from exterior
                  - "right-to-left": Simple sequential slicing
        camera_margin: Margin multiplier for camera viewport.
        full_depth_slices: Slice indices to render with full depth instead
                          of slice thickness. Use -1 for the last slice.

    Returns:
        A MeshSlicer instance configured with the specified strategy.

    Raises:
        ValueError: If the strategy name is not recognized.

    Example:
        >>> slicer = get_slicer("split-half")
        >>> slicer.load_mesh("model.stl")
    """
    if strategy not in _STRATEGIES:
        available = ", ".join(sorted(_STRATEGIES.keys()))
        raise ValueError(f"Unknown strategy: '{strategy}'. Available: {available}")

    slicer_class = _STRATEGIES[strategy]
    return slicer_class(camera_margin=camera_margin, full_depth_slices=full_depth_slices)


def list_strategies() -> list[str]:
    """
    Get a list of available slicing strategy names.

    Returns:
        List of strategy names that can be passed to get_slicer().
    """
    return sorted(_STRATEGIES.keys())


__all__ = [
    # Data Types
    "CameraSettings",
    "MeshSlice",
    "SliceHalf",
    # Base Class
    "MeshSlicer",
    # Strategy Implementations
    "RightToLeftSlicer",
    "SplitHalfSlicer",
    # Factory Functions
    "get_slicer",
    "list_strategies",
]
