"""
Depth map rendering module for converting 3D meshes to grayscale images.

This module provides functionality to render a 3D mesh from a fixed viewpoint
and produce a high-contrast grayscale depth map suitable for laser embossing.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import pyvista as pv
from numpy.typing import NDArray
from PIL import Image
from relief_slicer.slicer import CameraSettings


class DepthMapRenderer:
    """
    Renders a 3D mesh into a high-contrast grayscale depth map.

    The renderer uses parallel projection along the Y-axis to capture
    depth information, which is then normalized, and contrast-enhanced
    for optimal laser engraving results.

    Attributes:
        CONTRAST_GAMMA: Gamma correction factor for contrast enhancement.
        CLIP_BOTTOM_PERCENT: Percentage of depth range to clip from the bottom.

    Example:
        >>> renderer = DepthMapRenderer(
        ...     mesh=mesh,
        ...     canvas_width=2048,
        ...     canvas_height=2048,
        ...     camera_settings=camera_settings,
        ... )
        >>> renderer.save(Path("output/depth.png"))
        >>> mask = renderer.get_alpha_mask()
        >>> renderer.close()
    """

    CONTRAST_GAMMA: float = 1.5
    CLIP_BOTTOM_PERCENT: float = 0.05

    def __init__(
        self,
        mesh: pv.PolyData,
        canvas_width: int,
        canvas_height: int,
        camera_settings: CameraSettings,
    ) -> None:
        """
        Initialize the depth map renderer.

        Args:
            mesh: The PyVista mesh to render.
            canvas_width: Output image width in pixels.
            canvas_height: Output image height in pixels.
            camera_settings: Global camera settings for consistent scaling
                             across multiple renders.
        """
        self._mesh = mesh
        self._width = canvas_width
        self._height = canvas_height
        self._camera_settings = camera_settings

        self._plotter = pv.Plotter(
            off_screen=True,
            window_size=[self._width, self._height],
        )
        self._setup_camera()

    def _setup_camera(self) -> None:
        """Configure the plotter with parallel projection along the Y-axis."""
        self._plotter.clear()
        self._plotter.add_mesh(self._mesh, color="white", show_edges=False)
        self._plotter.enable_parallel_projection()
        self._plotter.view_vector([0, -1, 0], viewup=[0, 0, 1])

        # Use global camera settings for consistent scaling
        self._plotter.camera.parallel_scale = self._camera_settings.parallel_scale
        self._plotter.camera.focal_point = self._camera_settings.center
        # Position camera along Y-axis, looking at the center
        cam_pos = self._camera_settings.center.copy()
        cam_pos[1] -= 1000  # Move camera back along negative Y
        self._plotter.camera.position = cam_pos

        self._plotter.show(auto_close=False)

    def get_alpha_mask(self) -> NDArray[np.bool_]:
        """
        Get a boolean mask indicating mesh presence.

        Returns:
            A 2D boolean array where True indicates mesh pixels
            and False indicates empty background. Shape: (height, width).
        """
        _, mask = self._get_processed_depth_data()
        return mask

    def _get_processed_depth_data(
        self,
    ) -> tuple[NDArray[np.uint8], NDArray[np.bool_]]:
        """
        Process raw depth data into a contrast-enhanced grayscale image.

        Returns:
            A tuple containing:
            - grayscale_image: Uint8 array of depth values (0-255).
            - valid_mask: Boolean array indicating non-background pixels.
        """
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

        if not valid_mask.any():
            return np.zeros_like(depth_raw, dtype=np.uint8), valid_mask

        valid_depth = depth_raw[valid_mask]
        min_depth = valid_depth.min()
        max_depth = valid_depth.max()

        # Clip bottom percentage to improve contrast
        if self.CLIP_BOTTOM_PERCENT > 0:
            total_range = max_depth - min_depth
            clip_threshold = max_depth - (total_range * self.CLIP_BOTTOM_PERCENT)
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
        if self.CONTRAST_GAMMA != 1.0:
            normalized = np.power(normalized, self.CONTRAST_GAMMA)

        # Set background to black using the bitwise NOT operator ~
        normalized[~valid_mask] = 0

        grayscale_image = (normalized * 255).astype(np.uint8)
        return grayscale_image, valid_mask

    def save(self, filepath: str | Path) -> None:
        """
        Save the depth map as a PNG with transparency.

        The output is an RGBA image where the alpha channel masks
        the background (transparent) from the mesh (opaque).

        Args:
            filepath: The output file path for the PNG image.
        """
        filepath = Path(filepath) if isinstance(filepath, str) else filepath
        filepath.parent.mkdir(parents=True, exist_ok=True)

        grayscale_data, valid_mask = self._get_processed_depth_data()

        # Create RGBA image with transparency
        rgba_image = np.dstack(
            [
                grayscale_data,
                grayscale_data,
                grayscale_data,
                np.zeros_like(grayscale_data),
            ]
        )
        rgba_image[..., 3] = np.where(valid_mask, 255, 0)

        Image.fromarray(rgba_image.astype(np.uint8), "RGBA").save(filepath)
        print(f"  [Depth] Saved to {filepath}")

    def get_png_base64(self) -> str:
        """
        Get the depth map as a base64-encoded PNG string.

        Returns the same RGBA image as save() but encoded as a base64
        string suitable for embedding in SVG files.

        Returns:
            Base64-encoded PNG data as a string.
        """
        grayscale_data, valid_mask = self._get_processed_depth_data()

        # Create RGBA image with transparency
        rgba_image = np.dstack(
            [
                grayscale_data,
                grayscale_data,
                grayscale_data,
                np.zeros_like(grayscale_data),
            ]
        )
        rgba_image[..., 3] = np.where(valid_mask, 255, 0)

        # Encode to PNG in memory
        img = Image.fromarray(rgba_image.astype(np.uint8), "RGBA")
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        buffer.seek(0)

        return base64.b64encode(buffer.read()).decode("utf-8")

    def close(self) -> None:
        """Release plotter resources."""
        self._plotter.close()

    def __enter__(self) -> "DepthMapRenderer":
        """Enter the context manager."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit the context manager, releasing resources."""
        self.close()
