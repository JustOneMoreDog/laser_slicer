"""
Artifact merger module for combining depth maps and SVG paths.

This module provides functionality to merge raster depth maps (PNG) and
vector cut/score paths (SVG) into a single manufacturing-ready SVG file
scaled to real-world millimeters.
"""

from __future__ import annotations

import base64
import re
from pathlib import Path


class ArtifactMerger:
    """
    Combines raster depth maps and vector paths into production-ready SVGs.

    The merger takes PNG depth maps and SVG cut/score paths, embedding them
    into a single SVG file with proper scaling from pixels to millimeters.
    This output is suitable for laser cutting/engraving software.

    The output SVG contains three layers:
    - Engrave: The embedded depth map image for raster engraving
    - Score: Detail lines (blue) for vector scoring
    - Cut: Cutout paths (red) for vector cutting

    Example:
        >>> merger = ArtifactMerger(
        ...     width_mm=100.0,
        ...     height_mm=100.0,
        ...     width_px=2048,
        ...     height_px=2048,
        ... )
        >>> merger.merge(
        ...     depth_path=Path("depth.png"),
        ...     cutout_path=Path("cutout.svg"),
        ...     detail_path=Path("detail.svg"),
        ...     output_path=Path("output.svg"),
        ... )
    """

    def __init__(
        self,
        width_mm: float,
        height_mm: float,
        width_px: int,
        height_px: int,
    ) -> None:
        """
        Initialize the artifact merger.

        Args:
            width_mm: Output width in millimeters.
            height_mm: Output height in millimeters.
            width_px: Source width in pixels.
            height_px: Source height in pixels.
        """
        self._width_mm = width_mm
        self._height_mm = height_mm
        self._width_px = width_px
        self._height_px = height_px

    def _load_png_as_base64(self, filepath: Path) -> str:
        """
        Read a PNG file and convert to base64 for SVG embedding.

        Args:
            filepath: Path to the PNG file.

        Returns:
            Base64-encoded string of the PNG data, or empty string if
            the file does not exist.
        """
        if not filepath.exists():
            return ""

        data = filepath.read_bytes()
        return base64.b64encode(data).decode("utf-8")

    def _extract_paths_from_svg(self, filepath: Path) -> list[str]:
        """
        Extract path 'd' attributes from an SVG file.

        Args:
            filepath: Path to the SVG file.

        Returns:
            List of path data strings (the 'd' attribute values).
        """
        if not filepath.exists():
            return []

        content = filepath.read_text()
        # Regex to find path data d="..."
        # Works because MeshToSvg produces consistent output
        return re.findall(r'd="([^"]+)"', content)

    def merge(
        self,
        depth_path: str | Path,
        cutout_path: str | Path,
        detail_path: str | Path,
        output_path: str | Path,
    ) -> None:
        """
        Merge depth map and SVG paths into a single production SVG.

        The output SVG uses a viewBox in pixels mapped to mm dimensions,
        allowing vector software to automatically scale correctly.

        Args:
            depth_path: Path to the PNG depth map for engraving.
            cutout_path: Path to the SVG containing cut paths.
            detail_path: Path to the SVG containing score/detail paths.
            output_path: Path for the merged output SVG.
        """
        # Normalize paths
        depth_path = Path(depth_path) if isinstance(depth_path, str) else depth_path
        cutout_path = Path(cutout_path) if isinstance(cutout_path, str) else cutout_path
        detail_path = Path(detail_path) if isinstance(detail_path, str) else detail_path
        output_path = Path(output_path) if isinstance(output_path, str) else output_path

        # Load source data
        png_base64 = self._load_png_as_base64(depth_path)
        cut_paths = self._extract_paths_from_svg(cutout_path)
        detail_paths = self._extract_paths_from_svg(detail_path)

        # Build the SVG
        svg_content = self._build_svg(png_base64, cut_paths, detail_paths)

        # Save to disk
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(svg_content)

        print(f"  [Merged] Production file saved to {output_path}")

    def _build_svg(
        self,
        png_base64: str,
        cut_paths: list[str],
        detail_paths: list[str],
    ) -> str:
        """
        Build the merged SVG content string.

        Args:
            png_base64: Base64-encoded PNG data for the engrave layer.
            cut_paths: List of path data strings for the cut layer.
            detail_paths: List of path data strings for the score layer.

        Returns:
            Complete SVG file content as a string.
        """
        # viewBox in pixels, width/height in mm forces automatic scaling
        svg_lines = [
            '<?xml version="1.0" encoding="UTF-8" standalone="no"?>',
            f'<svg width="{self._width_mm:.2f}mm" height="{self._height_mm:.2f}mm" '
            f'viewBox="0 0 {self._width_px} {self._height_px}" '
            f'xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">',
            "  <defs>",
            "    <style>",
            "      .cut { fill: none; stroke: red; stroke-width: 1px; vector-effect: non-scaling-stroke; }",
            "      .score { fill: none; stroke: blue; stroke-width: 1px; vector-effect: non-scaling-stroke; }",
            "    </style>",
            "  </defs>",
            "",
            '  <g id="Engrave">',
        ]

        if png_base64:
            svg_lines.append(
                f'    <image width="{self._width_px}" height="{self._height_px}" '
                f'href="data:image/png;base64,{png_base64}" />'
            )

        svg_lines.append("  </g>")
        svg_lines.append("")
        svg_lines.append('  <g id="Score">')

        for path_data in detail_paths:
            svg_lines.append(f'    <path class="score" d="{path_data}" />')

        svg_lines.append("  </g>")
        svg_lines.append("")
        svg_lines.append('  <g id="Cut">')

        for path_data in cut_paths:
            svg_lines.append(f'    <path class="cut" d="{path_data}" />')

        svg_lines.append("  </g>")
        svg_lines.append("</svg>")

        return "\n".join(svg_lines)
