"""
Reusable rendering context for PyVista operations.

This module provides a shared rendering context that eliminates the overhead
of creating new PyVista plotters for each slice. The expensive OpenGL context
initialization happens once, and subsequent renders just swap out the mesh.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyvista as pv
import vtk
from numpy.typing import NDArray
from PIL import Image
from shapely.geometry import LineString

from relief_slicer.logging_config import get_logger
from relief_slicer.slicer import CameraSettings

logger = get_logger(__name__)


@dataclass
class DepthMapResult:
    """Result from depth map rendering."""

    grayscale: NDArray[np.uint8]
    """Grayscale depth values (0-255), shape (height, width)."""

    alpha_mask: NDArray[np.bool_]
    """Boolean mask where True = mesh pixel, False = background."""

    png_base64: str
    """Base64-encoded PNG with transparency."""


class RenderContext:
    """
    Reusable PyVista rendering context.

    Maintains a single plotter instance that can be reused across multiple
    mesh renders, avoiding the expensive OpenGL context creation for each slice.

    The context provides methods for:
    - Depth map rendering (grayscale images for laser engraving)
    - Silhouette extraction (edge lines for SVG paths)

    Example:
        >>> with RenderContext(2048, 2048, camera_settings, settings) as ctx:
        ...     for mesh_slice in slices:
        ...         depth = ctx.render_depth_map(mesh_slice.geometry)
        ...         lines = ctx.extract_silhouette_lines(mesh_slice.geometry)
    """

    def __init__(
        self,
        canvas_width: int,
        canvas_height: int,
        camera_settings: CameraSettings,
        contrast_gamma: float = 1.5,
        clip_bottom_percent: float = 0.05,
        camera_distance: float = 1000.0,
    ) -> None:
        """
        Initialize the render context.

        Args:
            canvas_width: Output canvas width in pixels.
            canvas_height: Output canvas height in pixels.
            camera_settings: Camera settings for consistent scaling.
            contrast_gamma: Gamma correction for depth map contrast.
            clip_bottom_percent: Percentage of depth values to clip from bottom.
            camera_distance: Distance from camera to model center.
        """
        self._width = canvas_width
        self._height = canvas_height
        self._camera_settings = camera_settings
        self._contrast_gamma = contrast_gamma
        self._clip_bottom_percent = clip_bottom_percent
        self._camera_distance = camera_distance

        # Create a single reusable plotter
        self._plotter = pv.Plotter(
            off_screen=True,
            window_size=[self._width, self._height],
        )
        self._plotter_initialized = False

    def _setup_camera(self, mesh: pv.PolyData, for_depth: bool = True) -> None:
        """
        Configure the plotter camera for the given mesh.

        Args:
            mesh: The mesh to render.
            for_depth: If True, use settings optimized for depth maps.
                      If False, use settings for silhouette extraction.
        """
        self._plotter.clear()

        if for_depth:
            self._plotter.add_mesh(mesh, color="white", show_edges=False)
        else:
            self._plotter.add_mesh(mesh, color="white")

        self._plotter.enable_parallel_projection()
        self._plotter.view_vector([0, -1, 0], viewup=[0, 0, 1])

        # Use global camera settings for consistent scaling
        self._plotter.camera.parallel_scale = self._camera_settings.parallel_scale
        self._plotter.camera.focal_point = self._camera_settings.center

        # Position camera along Y-axis, looking at the center
        cam_pos = self._camera_settings.center.copy()
        cam_pos[1] -= self._camera_distance  # Move camera back along negative Y
        self._plotter.camera.position = cam_pos

        if for_depth:
            # For depth maps, we need show() to initialize the render window
            if not self._plotter_initialized:
                self._plotter.show(auto_close=False)
                self._plotter_initialized = True
            else:
                self._plotter.render()
        else:
            # For silhouette, just render
            self._plotter.render()

    def render_depth_map(
        self,
        mesh: pv.PolyData,
        save_path: Path | None = None,
    ) -> DepthMapResult:
        """
        Render a depth map from the given mesh.

        Args:
            mesh: The PyVista mesh to render.
            save_path: Optional path to save the PNG. If None, not saved to disk.

        Returns:
            DepthMapResult containing grayscale data, alpha mask, and base64 PNG.
        """
        self._setup_camera(mesh, for_depth=True)

        # Get raw depth data
        depth_raw = self._plotter.get_image_depth()

        # Use transparent screenshot to reliably detect background
        rgba_snapshot = self._plotter.screenshot(
            None,
            transparent_background=True,
            return_img=True,
        )
        valid_mask: NDArray[np.bool_] = rgba_snapshot[:, :, 3] > 0

        # Fallback if shapes differ
        if depth_raw.shape != valid_mask.shape:
            valid_mask = ~np.isnan(depth_raw)

        # Process depth to grayscale
        grayscale = self._process_depth_to_grayscale(depth_raw, valid_mask)

        # Create RGBA image
        rgba_image = np.dstack(
            [
                grayscale,
                grayscale,
                grayscale,
                np.where(valid_mask, 255, 0).astype(np.uint8),
            ]
        )

        # Encode to base64
        img = Image.fromarray(rgba_image, "RGBA")
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        buffer.seek(0)
        png_base64 = base64.b64encode(buffer.read()).decode("utf-8")

        # Optionally save to disk
        if save_path is not None:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(save_path)
            logger.debug("  [Depth] Saved to %s", save_path)

        return DepthMapResult(
            grayscale=grayscale,
            alpha_mask=valid_mask,
            png_base64=png_base64,
        )

    def _process_depth_to_grayscale(
        self,
        depth_raw: NDArray,
        valid_mask: NDArray[np.bool_],
    ) -> NDArray[np.uint8]:
        """
        Process raw depth data into contrast-enhanced grayscale.

        Args:
            depth_raw: Raw depth values from the plotter.
            valid_mask: Boolean mask of valid (non-background) pixels.

        Returns:
            Grayscale image as uint8 array (0-255).
        """
        if not valid_mask.any():
            return np.zeros_like(depth_raw, dtype=np.uint8)

        valid_depth = depth_raw[valid_mask]
        min_depth = valid_depth.min()
        max_depth = valid_depth.max()

        # Clip bottom percentage to improve contrast
        if self._clip_bottom_percent > 0:
            total_range = max_depth - min_depth
            clip_threshold = max_depth - (total_range * self._clip_bottom_percent)
            depth_raw = np.clip(depth_raw, min_depth, clip_threshold)
            valid_depth = depth_raw[valid_mask]
            min_depth = valid_depth.min()
            max_depth = valid_depth.max()

        # Normalize to 0-1 range
        normalized = np.zeros_like(depth_raw)
        if max_depth - min_depth > 0:
            normalized[valid_mask] = (depth_raw[valid_mask] - min_depth) / (
                max_depth - min_depth
            )

        # Invert so closer = brighter
        normalized = 1 - normalized

        # Apply gamma correction for contrast
        if self._contrast_gamma != 1.0:
            normalized = np.power(normalized, self._contrast_gamma)

        # Set background to black
        normalized[~valid_mask] = 0

        return (normalized * 255).astype(np.uint8)

    def extract_silhouette_lines(
        self,
        mesh: pv.PolyData,
    ) -> list[LineString] | None:
        """
        Extract silhouette lines from the mesh as 2D LineStrings.

        Uses VTK's silhouette filter to find edge lines visible from
        the current camera position, then projects them to 2D pixels.

        Args:
            mesh: The PyVista mesh to extract silhouettes from.

        Returns:
            List of Shapely LineString objects in pixel coordinates,
            or None if the mesh has insufficient geometry.
        """
        self._setup_camera(mesh, for_depth=False)

        silhouette_filter = vtk.vtkPolyDataSilhouette()
        silhouette_filter.SetInputData(mesh)
        silhouette_filter.SetCamera(self._plotter.camera)
        silhouette_filter.SetEnableFeatureAngle(0)
        silhouette_filter.Update()

        silhouette_mesh = pv.wrap(silhouette_filter.GetOutput())

        if silhouette_mesh.n_points < 2:
            return []

        lines_2d: list[LineString] = []
        lines_array = silhouette_mesh.lines

        i = 0
        while i < len(lines_array):
            n_points = lines_array[i]
            segment_indices = lines_array[i + 1 : i + 1 + n_points]
            segment_points_3d = silhouette_mesh.points[segment_indices]

            # Project each 3D point to 2D pixels
            pixel_points = [self._world_to_pixel(tuple(p)) for p in segment_points_3d]

            if len(pixel_points) >= 2:
                lines_2d.append(LineString(pixel_points))

            i += n_points + 1

        return lines_2d

    def _world_to_pixel(
        self,
        point_3d: tuple[float, float, float],
    ) -> tuple[float, float]:
        """
        Convert a 3D world point to 2D pixel coordinates.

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
        return (x, self._height - y)

    def close(self) -> None:
        """Release plotter resources."""
        self._plotter.close()

    def __enter__(self) -> "RenderContext":
        """Enter the context manager."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit the context manager, releasing resources."""
        self.close()
