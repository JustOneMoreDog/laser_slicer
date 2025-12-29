"""
MeshSlicer module for loading, orienting, and slicing 3D meshes.

This module provides functionality to process STL files for laser slicing
applications. It handles mesh geometry operations without rendering concerns.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyvista as pv

if TYPE_CHECKING:
    from numpy.typing import NDArray


# =============================================================================
# Data Transfer Objects (DTOs)
# =============================================================================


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


# =============================================================================
# Abstract Base Classes (Interfaces)
# =============================================================================


class MeshLoader(ABC):
    """
    Abstract interface for mesh loading operations.

    Implementations of this interface handle the specifics of loading
    mesh data from various file formats.
    """

    @abstractmethod
    def load(self, file_path: Path) -> pv.PolyData:
        """
        Load a mesh from the specified file path.

        Args:
            file_path: The path to the mesh file.

        Returns:
            The loaded mesh as PyVista PolyData.

        Raises:
            FileNotFoundError: If the file does not exist.
            TypeError: If the file format is not supported.
        """


class MeshOrientationStrategy(ABC):
    """
    Abstract interface for mesh orientation strategies.

    Different slicing applications may require different mesh orientations.
    Implementations define specific orientation transformations.
    """

    @abstractmethod
    def orient(self, mesh: pv.PolyData) -> None:
        """
        Apply orientation transformation to the mesh in-place.

        Args:
            mesh: The mesh to orient. Modified in-place.
        """


# =============================================================================
# Concrete Implementations
# =============================================================================


class StlMeshLoader(MeshLoader):
    """
    Loader for STL (Stereolithography) mesh files.

    This implementation validates that the loaded file is a valid
    PolyData mesh suitable for slicing operations.
    """

    def load(self, file_path: Path) -> pv.PolyData:
        """
        Load an STL file and validate its format.

        Args:
            file_path: The path to the STL file.

        Returns:
            The loaded mesh as PyVista PolyData.

        Raises:
            FileNotFoundError: If the file does not exist.
            TypeError: If the loaded file is not a PolyData mesh.
        """
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        loaded_mesh = pv.read(file_path)

        if not isinstance(loaded_mesh, pv.PolyData):
            raise TypeError("Loaded file is not a PolyData mesh (STL).")

        return loaded_mesh


class SideProfileOrientation(MeshOrientationStrategy):
    """
    Orientation strategy that aligns the mesh for side-profile slicing.

    This strategy centers the mesh at the origin and rotates it -90 degrees
    around the Z-axis to align the side profile with the Y-axis.
    """

    def orient(self, mesh: pv.PolyData) -> None:
        """
        Center and rotate the mesh for side-profile viewing.

        The mesh is first centered at (0, 0, 0), then rotated -90 degrees
        around the Z-axis to align the side profile to the front (Y-axis).

        Args:
            mesh: The mesh to orient. Modified in-place.
        """
        # Center the mesh at origin
        center_offset: NDArray[np.floating] = -np.array(mesh.center)
        mesh.translate(center_offset, inplace=True)

        # Rotate to align side profile with Y-axis
        mesh.rotate_z(-90, inplace=True)


class CameraSettingsCalculator:
    """
    Calculator for determining camera settings that fit an entire mesh.

    This class computes the viewport dimensions and parallel projection
    scale needed to render the full mesh within a given canvas size,
    ensuring consistent rendering across all slices.
    """

    DEFAULT_MARGIN: float = 1.05  # 5% margin around the mesh

    def __init__(self, margin: float = DEFAULT_MARGIN) -> None:
        """
        Initialize the calculator with a margin factor.

        Args:
            margin: Multiplicative factor for viewport padding.
                    Default is 1.05 (5% margin).
        """
        self._margin = margin

    def calculate(
        self,
        mesh: pv.PolyData,
        canvas_width: int,
        canvas_height: int,
    ) -> CameraSettings:
        """
        Calculate camera settings to fit the entire mesh in the viewport.

        The calculation determines the viewport size in millimeters that
        will contain the mesh's XZ profile (viewed along the Y-axis),
        scaled to fit within the given canvas dimensions while preserving
        aspect ratio.

        Args:
            mesh: The mesh to calculate settings for.
            canvas_width: The target canvas width in pixels.
            canvas_height: The target canvas height in pixels.

        Returns:
            CameraSettings containing viewport dimensions and projection scale.
        """
        bounds = mesh.bounds
        # Bounds format: [xmin, xmax, ymin, ymax, zmin, zmax]

        # XZ plane dimensions (viewing along Y-axis)
        model_width_mm = bounds[1] - bounds[0]
        model_height_mm = bounds[5] - bounds[4]

        # Calculate aspect ratios
        model_aspect = model_width_mm / model_height_mm
        canvas_aspect = canvas_width / canvas_height

        # Determine viewport size to fit model within canvas
        view_width_mm: float
        view_height_mm: float

        if model_aspect > canvas_aspect:
            # Model is wider than canvas: constrain by width
            view_width_mm = model_width_mm
            view_height_mm = model_width_mm / canvas_aspect
        else:
            # Model is taller than canvas: constrain by height
            view_height_mm = model_height_mm
            view_width_mm = model_height_mm * canvas_aspect

        # Apply margin
        view_width_mm *= self._margin
        view_height_mm *= self._margin

        # VTK parallel scale is half the viewport height
        parallel_scale = view_height_mm / 2.0

        return CameraSettings(
            width_mm=view_width_mm,
            height_mm=view_height_mm,
            parallel_scale=parallel_scale,
            center=np.array(mesh.center),
        )


# =============================================================================
# Main Slicer Class
# =============================================================================


class MeshSlicer:
    """
    Orchestrates the loading, orientation, and slicing of 3D meshes.

    This class coordinates mesh processing operations by delegating to
    specialized components for loading and orientation. It maintains
    the mesh state and provides slicing functionality.

    Attributes:
        mesh: The currently loaded mesh, or None if no mesh is loaded.

    Example:
        >>> slicer = MeshSlicer()
        >>> slicer.load_mesh(Path("model.stl"))
        >>> slicer.orient_mesh()
        >>> for slice_data in slicer.generate_slices(slice_thickness=2.0):
        ...     process_slice(slice_data)
    """

    def __init__(
        self,
        loader: MeshLoader | None = None,
        orientation_strategy: MeshOrientationStrategy | None = None,
        camera_calculator: CameraSettingsCalculator | None = None,
    ) -> None:
        """
        Initialize the MeshSlicer with optional dependency injection.

        Args:
            loader: The mesh loader implementation. Defaults to StlMeshLoader.
            orientation_strategy: The orientation strategy. Defaults to
                                  SideProfileOrientation.
            camera_calculator: The camera settings calculator. Defaults to
                               CameraSettingsCalculator with default margin.
        """
        self._loader = loader or StlMeshLoader()
        self._orientation_strategy = orientation_strategy or SideProfileOrientation()
        self._camera_calculator = camera_calculator or CameraSettingsCalculator()
        self._mesh: pv.PolyData | None = None

    @property
    def mesh(self) -> pv.PolyData | None:
        """The currently loaded mesh, or None if no mesh is loaded."""
        return self._mesh

    def load_mesh(self, stl_path: str | Path) -> None:
        """
        Load a mesh from the specified file path.

        Args:
            stl_path: The path to the STL file (string or Path object).

        Raises:
            FileNotFoundError: If the file does not exist.
            TypeError: If the file is not a valid PolyData mesh.
        """
        file_path = Path(stl_path) if isinstance(stl_path, str) else stl_path
        print(f"Loading {file_path}...")

        self._mesh = self._loader.load(file_path)
        self._log_bounds("Mesh loaded")

    def orient_mesh(self) -> None:
        """
        Apply the configured orientation strategy to the mesh.

        Raises:
            ValueError: If no mesh has been loaded.
        """
        if self._mesh is None:
            raise ValueError("No mesh loaded.")

        self._orientation_strategy.orient(self._mesh)
        self._log_bounds("Mesh oriented")

    def get_slicing_bounds(self) -> SlicingBounds:
        """
        Get the boundaries for the slicing axis.

        The slicing axis is the Y-axis after orientation has been applied.

        Returns:
            SlicingBounds containing y_min, y_max, and total_depth.

        Raises:
            ValueError: If no mesh has been loaded.
        """
        if self._mesh is None:
            raise ValueError("No mesh loaded.")

        bounds = self._mesh.bounds
        y_min, y_max = bounds[2], bounds[3]

        return SlicingBounds(
            y_min=y_min,
            y_max=y_max,
            total_depth=y_max - y_min,
        )

    def generate_slices(
        self,
        slice_thickness: float,
    ) -> Generator[MeshSlice, None, None]:
        """
        Generate mesh slices by clipping along the Y-axis.

        This generator yields slices of the mesh, each representing a
        section of the specified thickness along the Y-axis. Empty slices
        (containing no geometry) are automatically skipped.

        Args:
            slice_thickness: The thickness of each slice in mesh units.

        Yields:
            MeshSlice objects containing the slice index and geometry.

        Raises:
            ValueError: If no mesh has been loaded.
        """
        if self._mesh is None:
            raise ValueError("No mesh loaded.")

        slicing_bounds = self.get_slicing_bounds()
        mesh_bounds = self._mesh.bounds

        current_y = slicing_bounds.y_min
        slice_index = 0

        while current_y < slicing_bounds.y_max:
            # Define clip box: [xmin, xmax, ymin, ymax, zmin, zmax]
            clip_bounds: list[float] = [
                mesh_bounds[0],
                mesh_bounds[1],
                current_y,
                current_y + slice_thickness,
                mesh_bounds[4],
                mesh_bounds[5],
            ]

            # Extract slice geometry
            clipped = self._mesh.clip_box(clip_bounds, invert=False)
            slice_geometry: pv.PolyData = clipped.extract_surface()

            # Only yield non-empty slices
            if slice_geometry.n_points > 0:
                yield MeshSlice(index=slice_index, geometry=slice_geometry)

            current_y += slice_thickness
            slice_index += 1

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

        return self._camera_calculator.calculate(
            mesh=self._mesh,
            canvas_width=canvas_width,
            canvas_height=canvas_height,
        )

    def _log_bounds(self, message: str) -> None:
        """
        Log the current mesh bounds to stdout.

        Args:
            message: A descriptive message to prefix the bounds output.
        """
        if self._mesh is None:
            return

        b = self._mesh.bounds
        print(
            f"{message}. Bounds: "
            f"X[{b[0]:.2f}, {b[1]:.2f}] "
            f"Y[{b[2]:.2f}, {b[3]:.2f}] "
            f"Z[{b[4]:.2f}, {b[5]:.2f}]"
        )


# =============================================================================
# Backwards Compatibility Alias
# =============================================================================

# For backwards compatibility, the old yield_slices method name is preserved
# as an alias. Users should migrate to generate_slices.
MeshSlicer.yield_slices = MeshSlicer.generate_slices  # type: ignore[attr-defined]
