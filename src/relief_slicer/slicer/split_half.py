"""
Split-half slicing strategy.

This module provides a slicing strategy that splits the mesh in half
and slices each half from the exterior toward the center, maximizing
surface detail capture for relief engraving.
"""

from __future__ import annotations

from typing import Generator

import pyvista as pv

from relief_slicer.logging_config import get_logger
from relief_slicer.slicer.base import MeshSlice, MeshSlicer, SliceHalf

logger = get_logger(__name__)


class SplitHalfSlicer(MeshSlicer):
    """
    Split-half slicing strategy for maximum surface detail.

    This strategy cuts the mesh in half along the X-axis, then:
    - Slices the first half from outside to center (rotation 90)
    - Slices the second half from outside to center (rotation -90)

    This ensures both sides of the model capture maximum surface detail
    by always slicing from the exterior toward the interior.

    Example:
        >>> slicer = SplitHalfSlicer()
        >>> slicer.load_mesh("model.stl")
        >>> for mesh_slice in slicer.generate_slices(slice_thickness=2.5):
        ...     process_slice(mesh_slice)
    """

    def __init__(
        self,
        camera_margin: float = MeshSlicer.DEFAULT_CAMERA_MARGIN,
        split_axis: str = "x",
        full_depth_slices: list[int] | None = None,
    ) -> None:
        """
        Initialize the SplitHalfSlicer.

        Args:
            camera_margin: Margin multiplier for camera viewport.
            split_axis: The axis to split the mesh along ('x', 'y', or 'z').
            full_depth_slices: Slice indices to render with full depth.
        """
        super().__init__(camera_margin=camera_margin, full_depth_slices=full_depth_slices)
        self._split_axis = split_axis
        self._current_half: SliceHalf = SliceHalf.LEFT

    def generate_slices(
        self,
        slice_thickness: float,
    ) -> Generator[MeshSlice, None, None]:
        """
        Generate mesh slices using the split-half strategy.

        The mesh is split in half, then each half is oriented and sliced
        from the exterior toward the center for maximum detail capture.

        Args:
            slice_thickness: The thickness of each slice in mesh units.

        Yields:
            MeshSlice objects containing the slice index and geometry.

        Raises:
            ValueError: If no mesh has been loaded.
        """
        if self._mesh is None:
            raise ValueError("No mesh loaded.")

        self.slice_index = 0  # Reset for each run

        # Store original mesh reference
        original_mesh = self._mesh

        # Split mesh in half
        first_half, second_half = self.slice_mesh_in_half(axis=self._split_axis)

        # Process first half (positive side, rotation 90 - slices left to right)
        # Golden angle faces RIGHT, so L-frame structural edge on LEFT is correct
        logger.info("--- Processing First Half (LEFT) ---")
        self._current_half = SliceHalf.LEFT
        self._mesh = first_half
        self.orient_mesh(rotation=90)
        self._log_bounds("First half oriented")

        yield from self._generate_slices_for_half(slice_thickness)

        # Process second half (negative side, rotation -90 - slices right to left)
        # Golden angle faces LEFT, so L-frame needs to be mirrored (structural on RIGHT)
        logger.info("--- Processing Second Half (RIGHT) ---")
        self._current_half = SliceHalf.RIGHT
        self._mesh = second_half
        self.orient_mesh(rotation=-90)
        self._log_bounds("Second half oriented")

        yield from self._generate_slices_for_half(slice_thickness)

        # Restore original mesh
        self._mesh = original_mesh

    def _generate_slices_for_half(
        self,
        slice_thickness: float,
    ) -> Generator[MeshSlice, None, None]:
        """
        Generate slices for the current mesh half.

        This is the core slicing loop, extracted to avoid duplication
        between the two halves.

        Args:
            slice_thickness: The thickness of each slice in mesh units.

        Yields:
            MeshSlice objects containing the slice index and geometry.
        """
        if self._mesh is None:
            return

        bounds = self._mesh.bounds
        y_min, y_max = bounds[2], bounds[3]
        current_y = y_min

        while current_y < y_max:
            # Use full depth if slice index is in full_depth_slices list
            use_full_depth = self.slice_index in self._full_depth_slices
            depth = y_max if use_full_depth else current_y + slice_thickness

            # Define clip box: [xmin, xmax, ymin, ymax, zmin, zmax]
            clip_bounds: list[float] = [
                bounds[0],
                bounds[1],
                current_y,
                depth,
                bounds[4],
                bounds[5],
            ]

            # Extract slice geometry
            clipped = self._mesh.clip_box(clip_bounds, invert=False)
            slice_geometry: pv.PolyData = clipped.extract_surface()

            # Only yield non-empty slices
            if slice_geometry.n_points > 0:
                yield MeshSlice(
                    index=self.slice_index,
                    geometry=slice_geometry,
                    half=self._current_half,
                )

            current_y += slice_thickness
            self.slice_index += 1
