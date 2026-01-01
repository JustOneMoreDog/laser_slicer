"""
3D mesh rendering and silhouette extraction.

This module handles PyVista/VTK camera setup, coordinate conversion
from 3D world space to 2D pixel space, and silhouette line extraction.
"""

from __future__ import annotations

import pyvista as pv
import vtk
from shapely.geometry import LineString
from relief_slicer.models import CameraSettings


class MeshRenderer:
    """
    Handles 3D mesh rendering and silhouette extraction.

    Sets up a parallel projection camera along the Y-axis and provides
    methods to convert 3D coordinates to 2D pixels and extract silhouette
    lines from the mesh.

    Attributes:
        width: Canvas width in pixels.
        height: Canvas height in pixels.
    """

    def __init__(
        self,
        mesh: pv.PolyData,
        canvas_width: int,
        canvas_height: int,
        camera_settings: CameraSettings,
    ) -> None:
        """
        Initialize the renderer with a mesh and canvas dimensions.

        Args:
            mesh: The PyVista mesh to render.
            canvas_width: Output width in pixels.
            canvas_height: Output height in pixels.
            camera_settings: Global camera settings for consistent scaling.
        """
        self._mesh = mesh
        self.width = canvas_width
        self.height = canvas_height
        self._camera_settings = camera_settings

        self._plotter = pv.Plotter(
            off_screen=True,
            window_size=[self.width, self.height],
        )
        self._setup_camera()

    def _setup_camera(self) -> None:
        """Configure parallel projection camera along the Y-axis."""
        self._plotter.add_mesh(self._mesh, color="white")
        self._plotter.enable_parallel_projection()
        self._plotter.view_vector([0, -1, 0], viewup=[0, 0, 1])

        # Use global camera settings for consistent scaling
        self._plotter.camera.parallel_scale = self._camera_settings.parallel_scale
        self._plotter.camera.focal_point = self._camera_settings.center
        cam_pos = self._camera_settings.center.copy()
        cam_pos[1] -= 1000  # Move camera back along negative Y
        self._plotter.camera.position = cam_pos

        self._plotter.render()

    def world_to_pixel(
        self,
        point_3d: tuple[float, float, float],
    ) -> tuple[float, float]:
        """
        Convert a 3D world point to 2D pixel coordinates.

        Uses VTK's coordinate conversion with the current camera settings.
        The Y coordinate is flipped because VTK origin is bottom-left
        while SVG origin is top-left.

        Args:
            point_3d: A 3D point as (x, y, z) tuple.

        Returns:
            A 2D point as (x, y) tuple in pixel coordinates.
        """
        coordinate = vtk.vtkCoordinate()
        coordinate.SetCoordinateSystemToWorld()
        coordinate.SetValue(point_3d)

        x, y = coordinate.GetComputedDoubleDisplayValue(self._plotter.renderer)

        # Flip Y: VTK (0,0) is bottom-left, SVG (0,0) is top-left
        return (x, self.height - y)

    def extract_silhouette_lines(self) -> list[LineString] | None:
        """
        Extract silhouette lines from the mesh as 2D LineStrings.

        Uses VTK's silhouette filter to find edge lines visible from
        the current camera position, then projects them to 2D pixels.

        Returns:
            List of Shapely LineString objects in pixel coordinates,
            or None if the mesh has insufficient geometry.
        """
        self._plotter.render()

        silhouette_filter = vtk.vtkPolyDataSilhouette()
        silhouette_filter.SetInputData(self._mesh)
        silhouette_filter.SetCamera(self._plotter.camera)
        silhouette_filter.SetEnableFeatureAngle(0)
        silhouette_filter.Update()

        silhouette_mesh = pv.wrap(silhouette_filter.GetOutput())

        if silhouette_mesh.n_points < 2:
            return None

        lines_2d: list[LineString] = []
        lines_array = silhouette_mesh.lines

        i = 0
        while i < len(lines_array):
            n_points = lines_array[i]
            segment_indices = lines_array[i + 1 : i + 1 + n_points]
            segment_points_3d = silhouette_mesh.points[segment_indices]

            # Project each 3D point to 2D pixels
            pixel_points = [self.world_to_pixel(tuple(p)) for p in segment_points_3d]

            if len(pixel_points) >= 2:
                lines_2d.append(LineString(pixel_points))

            i += n_points + 1

        return lines_2d

    def close(self) -> None:
        """Release plotter resources."""
        self._plotter.close()
