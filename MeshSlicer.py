import os
import numpy as np
import pyvista as pv
from typing import Generator, Tuple


class MeshSlicer:
    """
    Handles loading, orienting, and slicing of 3D meshes.
    Strictly handles geometry, not rendering.
    """

    mesh: pv.PolyData

    def __init__(self):
        pass

    def load_mesh(self, stl_path: str) -> None:
        """Loads and validates an STL file."""
        if not os.path.exists(stl_path):
            raise FileNotFoundError(f"File not found: {stl_path}")

        print(f"Loading {stl_path}...")
        loaded_mesh = pv.read(stl_path)

        if not isinstance(loaded_mesh, pv.PolyData):
            raise TypeError("Loaded file is not a PolyData mesh (STL).")

        self.mesh = loaded_mesh
        self._log_bounds("Mesh loaded")

    def orient_mesh(self) -> None:
        """
        Centers the mesh and rotates it -90 deg Z to face the 'Side Profile' (Y-axis).
        """
        if self.mesh is None:
            raise ValueError("No mesh loaded.")

        # 1. Center the mesh at (0,0,0)
        self.mesh.translate(-np.array(self.mesh.center), inplace=True)

        # 2. Rotate to Side View (Aligns Side Profile to Front/Y-axis)
        self.mesh.rotate_z(-90, inplace=True)

        self._log_bounds("Mesh oriented")

    def get_slicing_bounds(self) -> Tuple[float, float, float]:
        """Returns (y_min, y_max, total_depth) for the slicing axis."""
        bounds = self.mesh.bounds
        # We slice along Y because orient_mesh aligned the object length to Y
        y_min, y_max = bounds[2], bounds[3]
        return y_min, y_max, y_max - y_min

    def yield_slices(
        self, slice_thickness: float
    ) -> Generator[Tuple[int, pv.PolyData], None, None]:
        """
        Generator that physically clips the mesh into slices.
        Yields: (slice_index, slice_mesh)
        """
        y_min, y_max, _ = self.get_slicing_bounds()

        current_y = y_min
        slice_index = 0

        # We create a copy to ensure we are always clipping the full geometry
        # (Though clip_box doesn't mutate original by default, safer to be explicit)
        base_mesh = self.mesh
        bounds = base_mesh.bounds

        while current_y < y_max:
            # Define Clip Box [xmin, xmax, ymin, ymax, zmin, zmax]
            # Clip along Y, keep X and Z infinite (or bounded by mesh)
            clip_bounds = [
                bounds[0],
                bounds[1],
                current_y,
                current_y + slice_thickness,
                bounds[4],
                bounds[5],
            ]

            # Perform Clip
            # clip_box returns UnstructuredGrid, extract_surface converts back to PolyData
            slice_mesh = base_mesh.clip_box(clip_bounds, invert=False).extract_surface()

            if slice_mesh.n_points > 0:
                yield slice_index, slice_mesh

            current_y += slice_thickness
            slice_index += 1

    def _log_bounds(self, message: str) -> None:
        b = self.mesh.bounds
        print(
            f"{message}. Bounds: X[{b[0]:.2f}, {b[1]:.2f}] Y[{b[2]:.2f}, {b[3]:.2f}] Z[{b[4]:.2f}, {b[5]:.2f}]"
        )

    def get_global_camera_settings(self, canvas_width: int, canvas_height: int) -> dict:
        """
        Calculates the fixed camera dimensions needed to fit the ENTIRE model.
        This data is sent to ArtifactMerger to scale the SVG correctly.
        """
        bounds = self.mesh.bounds
        # Bounds format: [xmin, xmax, ymin, ymax, zmin, zmax]

        # We are viewing the XZ plane (Looking down Y)
        model_width_mm = bounds[1] - bounds[0]
        model_height_mm = bounds[5] - bounds[4]

        # Calculate Aspect Ratios
        model_aspect = model_width_mm / model_height_mm
        canvas_aspect = canvas_width / canvas_height

        # Determine the Viewport Size in mm (fitting the model inside the canvas)
        if model_aspect > canvas_aspect:
            # Model is wider than canvas: Fit to Width
            view_width_mm = model_width_mm
            view_height_mm = model_width_mm / canvas_aspect
        else:
            # Model is taller than canvas: Fit to Height
            view_height_mm = model_height_mm
            view_width_mm = model_height_mm * canvas_aspect

        # Add a 5% margin so the mesh isn't touching the edge of the SVG
        margin = 1.05
        view_width_mm *= margin
        view_height_mm *= margin

        # Calculate Parallel Scale (Half the height of the view)
        # This is the magic number VTK needs to lock the camera zoom.
        parallel_scale = view_height_mm / 2.0

        return {
            "width_mm": view_width_mm,
            "height_mm": view_height_mm,
            "parallel_scale": parallel_scale,
            "center": self.mesh.center,
        }
