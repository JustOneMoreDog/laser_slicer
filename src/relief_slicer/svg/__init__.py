"""
SVG generation module for converting silhouettes and masks to 2D vector graphics.

This subpackage provides functionality to:
- Convert alpha masks to unified polygon geometries
- Generate cutout paths with L-shaped alignment frames
- Create bridges connecting disconnected islands
- Generate detail/score paths from silhouette lines (with slice numbers)
- Write SVG files for laser cutting/scoring

Note:
    Silhouette extraction from 3D meshes is handled by RenderContext,
    not this module. This keeps PyVista rendering centralized for performance.

Example:
    >>> from relief_slicer.svg import SvgGenerator
    >>> generator = SvgGenerator(
    ...     canvas_width=2048,
    ...     canvas_height=2048,
    ...     pixel_per_mm=20.0,
    ...     silhouette_lines=lines_from_render_context,
    ...     config=settings,
    ... )
    >>> frame = generator.create_frame(global_bounds, slice_bounds)
    >>> detail_paths = generator.get_detail_paths(slice_index, frame)
    >>> cut_paths = generator.get_cutout_paths(alpha_mask, frame)
"""

from relief_slicer.svg.svg_generator import SvgGenerator
from relief_slicer.svg.bounds import Bounds, BoundsCalculator
from relief_slicer.svg.frame_config import FrameConfig, FrameConfigBuilder

__all__ = [
    "Bounds",
    "BoundsCalculator",
    "FrameConfig",
    "FrameConfigBuilder",
    "SvgGenerator",
]
