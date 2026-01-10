"""
Base slicer class and associated types.

This module provides the abstract base class for mesh slicing strategies
along with the data types used throughout the slicing process.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Generator

import numpy as np
import pyvista as pv
from numpy.typing import NDArray

from relief_slicer.logging_config import get_logger

logger = get_logger(__name__)


# =============================================================================
# Data Types
# =============================================================================


class SliceHalf(Enum):
    """Indicates which half of a split-half model a slice belongs to.

    LEFT: First half, sliced left-to-right (golden angle faces right)
    RIGHT: Second half, sliced right-to-left (golden angle faces left)
    FULL: Not split (e.g., right-to-left strategy)
    """

    LEFT = "left"
    RIGHT = "right"
    FULL = "full"


@dataclass(frozen=True)
class CameraSettings:
    """
    Camera configuration for consistent rendering across slices.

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
    A single slice extracted from the mesh.

    Attributes:
        index: The zero-based index of this slice in the sequence.
        geometry: The PyVista PolyData geometry for this slice.
        half: Which half of a split model this slice belongs to.
    """

    index: int
    geometry: pv.PolyData
    half: SliceHalf = SliceHalf.FULL


# =============================================================================
# Base Slicer Class
# =============================================================================


class MeshSlicer(ABC):
    """
    Abstract base class for mesh slicing strategies.

    This class provides shared functionality for loading, orienting, and
    preparing meshes for slicing. Subclasses implement the specific slicing
    strategy via the abstract `generate_slices` method.

    Attributes:
        mesh: The currently loaded mesh, or None if no mesh is loaded.

    Example:
        >>> from relief_slicer.slicer import get_slicer
        >>> slicer = get_slicer("split-half")
        >>> slicer.load_mesh("model.stl")
        >>> for mesh_slice in slicer.generate_slices(slice_thickness=2.5):
        ...     process_slice(mesh_slice)
    """

    DEFAULT_CAMERA_MARGIN: float = 1.25  # 25% margin for border frame

    def __init__(
        self,
        camera_margin: float = DEFAULT_CAMERA_MARGIN,
        full_depth_slices: list[int] | None = None,
    ) -> None:
        """
        Initialize the MeshSlicer.

        Args:
            camera_margin: Margin multiplier for camera viewport. 1.25 = 25%
                          extra space around the model for frame/padding.
            full_depth_slices: Slice indices to render with full depth instead
                              of slice thickness. Use -1 for the last slice.
        """
        self._mesh: pv.PolyData | None = None
        self._camera_margin = camera_margin
        self._full_depth_slices = full_depth_slices or []
        self.slice_index: int = 0

    @property
    def mesh(self) -> pv.PolyData | None:
        """The currently loaded mesh, or None if no mesh is loaded."""
        return self._mesh

    def load_mesh(self, stl_path: str | Path) -> None:
        """
        Load an STL mesh from a file path.

        Args:
            stl_path: The path to the STL file. Can be absolute or relative
                     to the models/ directory.

        Raises:
            FileNotFoundError: If the file does not exist.
            TypeError: If the file is not a valid PolyData mesh.
        """
        file_path = Path(stl_path) if isinstance(stl_path, str) else stl_path

        # If absolute path, use directly; otherwise look in models/
        if file_path.is_absolute():
            model_path = file_path
        else:
            model_path = Path(f"models/{file_path}").resolve()

        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: '{model_path}'")

        logger.info("Loading %s...", file_path)
        loaded_mesh = pv.read(model_path)

        if not isinstance(loaded_mesh, pv.PolyData):
            raise TypeError("Loaded file is not a PolyData mesh (STL).")

        self._mesh = loaded_mesh
        self._log_bounds("Mesh loaded")

    def orient_mesh(self, rotation: int = -90) -> None:
        """
        Center mesh at origin and rotate for side-profile viewing.

        The mesh is first centered at (0, 0, 0), then rotated around
        the Z-axis to align the side profile with the Y-axis.

        Args:
            rotation: Degrees to rotate around Z-axis. Default is -90.

        Raises:
            ValueError: If no mesh has been loaded.
        """
        if self._mesh is None:
            raise ValueError("No mesh loaded.")

        # Center the mesh at origin
        center_offset: NDArray[np.floating] = -np.array(self._mesh.center)
        self._mesh.translate(center_offset, inplace=True)

        # Rotate to align side profile with Y-axis
        self._mesh.rotate_z(rotation, inplace=True)
        self._log_bounds("Mesh oriented")

    def slice_mesh_in_half(
        self,
        axis: str = "x",
    ) -> tuple[pv.PolyData, pv.PolyData]:
        """
        Slice the mesh in half along a specified axis.

        This method clips the mesh at its center along the given axis,
        returning both halves. The original mesh is not modified.

        Args:
            axis: The axis to slice along ('x', 'y', or 'z'). Default is 'x'.

        Returns:
            A tuple of (positive_half, negative_half) PyVista PolyData meshes.

        Raises:
            ValueError: If no mesh has been loaded.
            ValueError: If axis is not 'x', 'y', or 'z'.
        """
        if self._mesh is None:
            raise ValueError("No mesh loaded.")

        axis = axis.lower()
        if axis not in ("x", "y", "z"):
            raise ValueError(f"Invalid axis '{axis}'. Must be 'x', 'y', or 'z'.")

        center = self._mesh.center
        axis_index = {"x": 0, "y": 1, "z": 2}[axis]

        # Clip to get positive half
        normal = [0.0, 0.0, 0.0]
        normal[axis_index] = 1.0
        positive_half = self._mesh.clip(normal=normal, origin=center)

        # Clip to get negative half
        negative_normal = [0.0, 0.0, 0.0]
        negative_normal[axis_index] = -1.0
        negative_half = self._mesh.clip(normal=negative_normal, origin=center)

        logger.info("Mesh sliced in half along %s-axis", axis.upper())
        logger.info("  Negative half: %d points", negative_half.n_points)
        logger.info("  Positive half: %d points", positive_half.n_points)

        return positive_half, negative_half

    def get_global_camera_settings(
        self,
        canvas_width: int,
        canvas_height: int,
    ) -> CameraSettings:
        """
        Calculate camera settings for consistent rendering across all slices.

        These settings ensure that all slice renderings use the same viewport
        dimensions, allowing them to be properly aligned when merged.

        Args:
            canvas_width: The target canvas width in pixels.
            canvas_height: The target canvas height in pixels.

        Returns:
            CameraSettings for rendering the mesh.

        Raises:
            ValueError: If no mesh has been loaded.
        """
        if self._mesh is None:
            raise ValueError("No mesh loaded.")

        bounds = self._mesh.bounds
        # Bounds format: [xmin, xmax, ymin, ymax, zmin, zmax]

        # XZ plane dimensions (viewing along Y-axis)
        model_width_mm = bounds[1] - bounds[0]
        model_height_mm = bounds[5] - bounds[4]

        # Calculate aspect ratios
        model_aspect = model_width_mm / model_height_mm
        canvas_aspect = canvas_width / canvas_height

        # Determine viewport size to fit model within canvas
        if model_aspect > canvas_aspect:
            # Model is wider than canvas: constrain by width
            view_width_mm = model_width_mm
            view_height_mm = model_width_mm / canvas_aspect
        else:
            # Model is taller than canvas: constrain by height
            view_height_mm = model_height_mm
            view_width_mm = model_height_mm * canvas_aspect

        # Apply margin
        view_width_mm *= self._camera_margin
        view_height_mm *= self._camera_margin

        # VTK parallel scale is half the viewport height
        parallel_scale = view_height_mm / 2.0

        return CameraSettings(
            width_mm=view_width_mm,
            height_mm=view_height_mm,
            parallel_scale=parallel_scale,
            center=np.array([0.0, 0.0, 0.0]),
        )

    @abstractmethod
    def generate_slices(
        self,
        slice_thickness: float,
    ) -> Generator[MeshSlice, None, None]:
        """
        Generate mesh slices using the strategy's algorithm.

        Args:
            slice_thickness: The thickness of each slice in mesh units.

        Yields:
            MeshSlice objects containing the slice index and geometry.

        Raises:
            ValueError: If no mesh has been loaded.
        """

    def _log_bounds(self, message: str) -> None:
        """
        Log the current mesh bounds.

        Args:
            message: A descriptive message to prefix the bounds output.
        """
        if self._mesh is None:
            return

        b = self._mesh.bounds
        logger.info(
            "%s. Bounds: X[%.2f, %.2f] Y[%.2f, %.2f] Z[%.2f, %.2f]",
            message,
            b[0],
            b[1],
            b[2],
            b[3],
            b[4],
            b[5],
        )
