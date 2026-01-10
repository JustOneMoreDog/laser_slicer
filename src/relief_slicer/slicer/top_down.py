"""
Top-down slicing strategy.

This module provides a slicing strategy that processes the mesh
from top (maximum Z) to bottom (minimum Z), looking down at the model.
"""

from __future__ import annotations

from typing import Generator

import pyvista as pv

from relief_slicer.slicer.base import MeshSlice, MeshSlicer


class TopDownSlicer(MeshSlicer):
    """
    Top-down slicing along the Z-axis.

    This strategy slices the mesh from z_max down to z_min, viewing the
    model from above. The camera looks down the Z-axis (negative Z direction)
    with Y as the up vector.

    This is useful for models where the top surface contains the most
    important detail (e.g., terrain maps, bas-reliefs viewed from above).

    Example:
        >>> slicer = TopDownSlicer()
        >>> slicer.load_mesh("model.stl")
        >>> for mesh_slice in slicer.generate_slices(slice_thickness=2.5):
        ...     process_slice(mesh_slice)
    """

    def orient_mesh(self, rotation: int = 0) -> None:
        """
        Center mesh at origin for top-down viewing.

        For top-down slicing, we don't rotate - just center at origin.
        The camera will look down the Z-axis.

        Args:
            rotation: Ignored for top-down slicing.

        Raises:
            ValueError: If no mesh has been loaded.
        """
        if self._mesh is None:
            raise ValueError("No mesh loaded.")

        # Center the mesh at origin
        import numpy as np

        center_offset = -np.array(self._mesh.center)
        self._mesh.translate(center_offset, inplace=True)
        self._log_bounds("Mesh centered for top-down view")

    def generate_slices(
        self,
        slice_thickness: float,
    ) -> Generator[MeshSlice, None, None]:
        """
        Generate mesh slices by clipping along the Z-axis (top to bottom).

        This generator yields slices of the mesh, each representing a
        section of the specified thickness along the Z-axis. Slices are
        generated from the top (z_max) down to the bottom (z_min).
        Empty slices (containing no geometry) are automatically skipped.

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
        bounds = self._mesh.bounds
        z_min, z_max = bounds[4], bounds[5]

        # Start from the top and work down
        current_z = z_max

        while current_z > z_min:
            z_bottom = max(current_z - slice_thickness, z_min)

            # Define clip box: [xmin, xmax, ymin, ymax, zmin, zmax]
            clip_bounds: list[float] = [
                bounds[0],
                bounds[1],
                bounds[2],
                bounds[3],
                z_bottom,
                current_z,
            ]

            # Extract slice geometry
            clipped = self._mesh.clip_box(clip_bounds, invert=False)
            slice_geometry: pv.PolyData = clipped.extract_surface()

            # Only yield non-empty slices
            if slice_geometry.n_points > 0:
                yield MeshSlice(index=self.slice_index, geometry=slice_geometry)

            current_z -= slice_thickness
            self.slice_index += 1
