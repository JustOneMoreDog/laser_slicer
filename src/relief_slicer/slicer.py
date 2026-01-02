"""
MeshSlicer module for loading, orienting, and slicing 3D meshes.

This module provides the core slicing functionality, including:
- Abstract interfaces for mesh loading and orientation strategies
- Concrete implementations for STL files and side-profile orientation
- The main MeshSlicer orchestrator class
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Generator
from pathlib import Path
from typing import Optional

import numpy as np
from numpy.typing import NDArray
import pyvista as pv

from relief_slicer.dtypes import CameraSettings, MeshSlice, SlicingBounds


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

    def load(self, filename: Path) -> pv.PolyData:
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
        model_path = Path(f"models/{filename}").resolve()
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found in models directory: '{model_path}'"
            )

        loaded_mesh = pv.read(model_path)

        if not isinstance(loaded_mesh, pv.PolyData):
            raise TypeError("Loaded file is not a PolyData mesh (STL).")

        return loaded_mesh


class SideProfileOrientation(MeshOrientationStrategy):
    """
    Orientation strategy that aligns the mesh for side-profile slicing.

    This strategy centers the mesh at the origin and rotates it -90 degrees
    around the Z-axis to align the side profile with the Y-axis.
    """

    def orient(self, mesh: pv.PolyData, rotation=-90) -> None:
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
        mesh.rotate_z(rotation, inplace=True)


class CameraSettingsCalculator:
    """
    Calculator for determining camera settings that fit an entire mesh.

    This class computes the viewport dimensions and parallel projection
    scale needed to render the full mesh within a given canvas size,
    ensuring consistent rendering across all slices.
    """

    DEFAULT_MARGIN: float = 1.25  # 25% margin to accommodate border frame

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

        # Center is always at origin since orientation centers the mesh
        return CameraSettings(
            width_mm=view_width_mm,
            height_mm=view_height_mm,
            parallel_scale=parallel_scale,
            center=np.array([0.0, 0.0, 0.0]),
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

    Two slicing strategies are available:
    - generate_slices(): Simple right-to-left slicing
    - generate_slices_split(): Split-half strategy for maximum detail (default)

    Attributes:
        mesh: The currently loaded mesh, or None if no mesh is loaded.

    Example:
        >>> slicer = MeshSlicer()
        >>> slicer.load_mesh(Path("model.stl"))
        >>> # Use split-half strategy (recommended for relief engraving)
        >>> for mesh_slice in slicer.generate_slices_split(slice_thickness=2.5):
        ...     process_slice(mesh_slice)
    """

    def __init__(
        self,
        loader: MeshLoader | None = None,
        orientation_strategy: MeshOrientationStrategy | None = None,
        camera_calculator: CameraSettingsCalculator | None = None,
        camera_margin: float = 1.25,
    ) -> None:
        """
        Initialize the MeshSlicer with optional dependency injection.

        Args:
            loader: The mesh loader implementation. Defaults to StlMeshLoader.
            orientation_strategy: The orientation strategy. Defaults to
                                  SideProfileOrientation.
            camera_calculator: The camera settings calculator. Defaults to
                               CameraSettingsCalculator with default margin.
            camera_margin: Margin multiplier for camera viewport. 1.25 = 25%
                          extra space around the model for frame/padding.
        """
        self._loader = loader or StlMeshLoader()
        self._orientation_strategy = orientation_strategy or SideProfileOrientation()
        self._camera_calculator = camera_calculator or CameraSettingsCalculator(
            margin=camera_margin
        )
        self._mesh: pv.PolyData | None = None
        self.slice_index = 0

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

    def set_mesh(self, mesh: pv.PolyData) -> None:
        self._mesh = mesh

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
            A tuple of (negative_half, positive_half) PyVista PolyData meshes.
            - negative_half: The portion on the negative side of the axis center.
            - positive_half: The portion on the positive side of the axis center.

        Raises:
            ValueError: If no mesh has been loaded.
            ValueError: If axis is not 'x', 'y', or 'z'.
        """
        if self._mesh is None:
            raise ValueError("No mesh loaded.")

        axis = axis.lower()
        if axis not in ("x", "y", "z"):
            raise ValueError(f"Invalid axis '{axis}'. Must be 'x', 'y', or 'z'.")

        # Get the center point for the clip plane
        center = self._mesh.center

        # Define the normal vector based on axis
        axis_index = {"x": 0, "y": 1, "z": 2}[axis]
        normal = [0.0, 0.0, 0.0]
        normal[axis_index] = 1.0

        # Clip to get positive half (normal points toward kept geometry)
        positive_half = self._mesh.clip(normal=normal, origin=center)

        # Clip to get negative half (invert normal)
        negative_normal = [0.0, 0.0, 0.0]
        negative_normal[axis_index] = -1.0
        negative_half = self._mesh.clip(normal=negative_normal, origin=center)

        print(f"Mesh sliced in half along {axis.upper()}-axis")
        print(f"  Negative half: {negative_half.n_points} points")
        print(f"  Positive half: {positive_half.n_points} points")

        return positive_half, negative_half

    def orient_mesh(self, rotation: Optional[int] = None) -> None:
        """
        Apply the configured orientation strategy to the mesh.

        Raises:
            ValueError: If no mesh has been loaded.
        """
        if self._mesh is None:
            raise ValueError("No mesh loaded.")

        if rotation:
            self._orientation_strategy.orient(self._mesh, rotation)
        else:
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
        Generate mesh slices by clipping along the Y-axis (right to left).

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
                yield MeshSlice(index=self.slice_index, geometry=slice_geometry)

            current_y += slice_thickness
            self.slice_index += 1

    def generate_slices_split(
        self,
        slice_thickness: float,
        split_axis: str = "x",
    ) -> Generator[tuple[MeshSlice, CameraSettings], None, None]:
        """
        Generate mesh slices using the split-half strategy for maximum detail.

        This method cuts the mesh in half along the specified axis, then:
        - Slices the first half from outside to center (rotation 90)
        - Slices the second half from outside to center (rotation -90)

        This ensures both sides of the model capture maximum surface detail
        by always slicing from the exterior toward the interior.

        Args:
            slice_thickness: The thickness of each slice in mesh units.
            split_axis: The axis to split the mesh along ('x', 'y', or 'z').
                       Default is 'x'.

        Yields:
            Tuple of (MeshSlice, CameraSettings) for each slice.
            The CameraSettings are calculated per-half for proper rendering.

        Raises:
            ValueError: If no mesh has been loaded.

        Example:
            >>> slicer = MeshSlicer()
            >>> slicer.load_mesh(Path("model.stl"))
            >>> for mesh_slice, camera_settings in slicer.generate_slices_split(2.5):
            ...     process_slice(mesh_slice, camera_settings)
        """
        if self._mesh is None:
            raise ValueError("No mesh loaded.")

        # Store original mesh reference
        original_mesh = self._mesh

        # Split mesh in half
        first_half, second_half = self.slice_mesh_in_half(axis=split_axis)

        # Process first half (positive side, rotation 90 - slices left to right)
        print("--- Processing First Half ---")
        self._mesh = first_half
        self._orientation_strategy.orient(self._mesh, rotation=90)
        self._log_bounds("First half oriented")

        for mesh_slice in self.generate_slices(slice_thickness):
            yield mesh_slice

        # Process second half (negative side, rotation -90 - slices right to left)
        print("--- Processing Second Half ---")
        self._mesh = second_half
        self._orientation_strategy.orient(self._mesh, rotation=-90)
        self._log_bounds("Second half oriented")

        for mesh_slice in self.generate_slices(slice_thickness):
            yield mesh_slice

        # Restore original mesh
        self._mesh = original_mesh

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
