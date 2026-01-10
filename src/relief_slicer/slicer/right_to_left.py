"""
Right-to-left slicing strategy.

This module provides a simple slicing strategy that processes the mesh
from the minimum Y coordinate to the maximum Y coordinate.
"""

from __future__ import annotations

from typing import Generator

import pyvista as pv

from relief_slicer.slicer.base import MeshSlice, MeshSlicer


class RightToLeftSlicer(MeshSlicer):
    """
    Simple right-to-left slicing along the Y-axis.

    This strategy slices the mesh sequentially from y_min to y_max,
    yielding slices of the specified thickness. This is suitable for
    meshes where a single viewing direction captures adequate detail.

    Example:
        >>> slicer = RightToLeftSlicer()
        >>> slicer.load_mesh("model.stl")
        >>> for mesh_slice in slicer.generate_slices(slice_thickness=2.5):
        ...     process_slice(mesh_slice)
    """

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

        self.slice_index = 0  # Reset for each run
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
                yield MeshSlice(index=self.slice_index, geometry=slice_geometry)

            current_y += slice_thickness
            self.slice_index += 1
