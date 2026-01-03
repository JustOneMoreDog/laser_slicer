"""
SVG generation module for converting 3D meshes to 2D vector graphics.

This subpackage provides functionality to:
- Extract silhouettes from 3D meshes
- Generate cutout paths with bridges connecting disconnected islands
- Add border frames for manufacturing alignment
- Write SVG files for laser cutting/scoring

Example:
    >>> from relief_slicer.svg import MeshToSvgConverter
    >>> converter = MeshToSvgConverter(
    ...     mesh=mesh,
    ...     canvas_width=2048,
    ...     canvas_height=2048,
    ...     pixel_per_mm=20.0,
    ...     camera_settings=camera_settings,
    ... )
    >>> converter.save_detail_svg(Path("detail.svg"))
    >>> converter.save_cutout_svg(Path("cutout.svg"), alpha_mask)
    >>> converter.close()
"""

from relief_slicer.svg.converter import MeshToSvgConverter
from relief_slicer.svg.types import Bounds, CanvasDimensions

__all__ = [
    "Bounds",
    "CanvasDimensions",
    "MeshToSvgConverter",
]
