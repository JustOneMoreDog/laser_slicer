import numpy as np
import pyvista as pv
from PIL import Image
from typing import Tuple


class MeshToDepthMap:
    """
    Renders a 3D mesh into a high-contrast grayscale depth map.
    """

    # --- Configuration ---
    CONTRAST_GAMMA: float = 1.5
    CLIP_BOTTOM_PERCENT: float = 0.05

    def __init__(self, mesh: pv.PolyData, canvas_width: int, canvas_height: int):
        self.mesh = mesh
        self.width = canvas_width
        self.height = canvas_height

        self.plotter = pv.Plotter(
            off_screen=True, window_size=[self.width, self.height]
        )
        self._setup_camera()

    def _setup_camera(self) -> None:
        self.plotter.clear()
        self.plotter.add_mesh(self.mesh, color="white", show_edges=False)
        self.plotter.enable_parallel_projection()
        self.plotter.view_vector([0, -1, 0], viewup=[0, 0, 1])
        self.plotter.reset_camera()
        self.plotter.show(auto_close=False)

    def get_alpha_mask(self) -> np.ndarray:
        """
        Returns the boolean Alpha Mask (True=Wood, False=Empty).
        Dimensions: (Height, Width)
        """
        # We need to render/screenshot to get the mask
        _, mask = self._get_processed_depth_data()
        return mask

    def _get_processed_depth_data(self) -> Tuple[np.ndarray, np.ndarray]:
        depth_raw = self.plotter.get_image_depth()

        # Reliable Background Check via Transparent Screenshot
        rgba_snapshot = self.plotter.screenshot(
            None, transparent_background=True, return_img=True
        )
        valid_mask = rgba_snapshot[:, :, 3] > 0

        if depth_raw.shape != valid_mask.shape:
            # Fallback if shapes differ
            valid_mask = ~np.isnan(depth_raw)

        if not valid_mask.any():
            return np.zeros_like(depth_raw, dtype=np.uint8), valid_mask

        valid_depth = depth_raw[valid_mask]
        min_d = valid_depth.min()
        max_d = valid_depth.max()

        if self.CLIP_BOTTOM_PERCENT > 0:
            total_range = max_d - min_d
            clip_threshold = max_d - (total_range * self.CLIP_BOTTOM_PERCENT)
            depth_raw = np.clip(depth_raw, min_d, clip_threshold)
            valid_depth = depth_raw[valid_mask]

        min_d = valid_depth.min()
        max_d = valid_depth.max()

        normalized = np.zeros_like(depth_raw)
        if max_d - min_d > 0:
            normalized[valid_mask] = (depth_raw[valid_mask] - min_d) / (max_d - min_d)

        normalized = 1 - normalized

        if self.CONTRAST_GAMMA != 1.0:
            normalized = np.power(normalized, self.CONTRAST_GAMMA)

        normalized[~valid_mask] = 0
        grayscale_img = (normalized * 255).astype(np.uint8)

        return grayscale_img, valid_mask

    def save(self, filename: str) -> None:
        img_data, valid_mask = self._get_processed_depth_data()
        rgba_img = np.dstack((img_data, img_data, img_data, np.zeros_like(img_data)))
        rgba_img[..., 3] = np.where(valid_mask, 255, 0)

        import os

        os.makedirs(os.path.dirname(filename), exist_ok=True)
        Image.fromarray(rgba_img.astype(np.uint8), "RGBA").save(filename)
        print(f"  [Depth] Saved to {filename}")

    def close(self) -> None:
        self.plotter.close()
