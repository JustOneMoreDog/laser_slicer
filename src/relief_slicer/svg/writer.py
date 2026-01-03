"""
SVG file writing utilities.

This module handles conversion of Shapely geometries to SVG path
strings and writing complete SVG files.
"""

from __future__ import annotations

from pathlib import Path

from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry


class SvgWriter:
    """
    Writes Shapely geometries to SVG files.

    Converts geometry objects to SVG path 'd' attribute strings
    and generates complete SVG documents.
    """

    def __init__(
        self,
        canvas_width: int,
        canvas_height: int,
        stroke_width: str = "0.5",
    ) -> None:
        """
        Initialize the SVG writer.

        Args:
            canvas_width: SVG canvas width in pixels.
            canvas_height: SVG canvas height in pixels.
            stroke_width: Stroke width for paths.
        """
        self._width = canvas_width
        self._height = canvas_height
        self._stroke_width = stroke_width

    def geometry_to_paths(self, geometry: BaseGeometry) -> list[str]:
        """
        Convert a Shapely geometry to SVG path 'd' attribute strings.

        Recursively handles LineStrings, Polygons, and multi-geometries.

        Args:
            geometry: The geometry to convert.

        Returns:
            List of SVG path 'd' attribute strings.
        """
        paths: list[str] = []

        if geometry.is_empty:
            return paths

        if isinstance(geometry, LineString):
            path_d = self._linestring_to_path(geometry)
            if path_d:
                paths.append(path_d)

        elif isinstance(geometry, Polygon):
            # Convert exterior ring
            paths.extend(self.geometry_to_paths(geometry.exterior))
            # Convert interior rings (holes)
            for interior in geometry.interiors:
                paths.extend(self.geometry_to_paths(interior))

        elif hasattr(geometry, "geoms"):
            # Handle Multi* and GeometryCollection
            for part in geometry.geoms:
                paths.extend(self.geometry_to_paths(part))

        return paths

    def _linestring_to_path(self, linestring: LineString) -> str | None:
        """
        Convert a LineString to an SVG path 'd' string.

        Args:
            linestring: The LineString to convert.

        Returns:
            SVG path 'd' attribute string, or None if invalid.
        """
        coords = list(linestring.coords)

        if len(coords) < 2:
            return None

        # Start with Move command
        d = f"M {coords[0][0]:.2f} {coords[0][1]:.2f} "

        # Add Line commands for remaining points
        for x, y in coords[1:]:
            d += f"L {x:.2f} {y:.2f} "

        return d

    def write_svg(
        self,
        geometry: BaseGeometry,
        filepath: str | Path,
        stroke_color: str,
    ) -> None:
        """
        Write geometry to an SVG file.

        Args:
            geometry: The geometry to write.
            filepath: Output file path.
            stroke_color: CSS color for the stroke.
        """
        filepath = Path(filepath) if isinstance(filepath, str) else filepath
        filepath.parent.mkdir(parents=True, exist_ok=True)

        path_strings = self.geometry_to_paths(geometry)

        svg_lines = [
            f'<svg version="1.1" width="{self._width}" height="{self._height}" '
            f'xmlns="http://www.w3.org/2000/svg">',
            "",
        ]

        for d in path_strings:
            svg_lines.append(
                f'<path d="{d}" stroke="{stroke_color}" '
                f'stroke-width="{self._stroke_width}" fill="none" />'
            )

        svg_lines.append("</svg>")

        filepath.write_text("\n".join(svg_lines))

    def write_svg_from_paths(
        self,
        path_strings: list[str],
        filepath: str | Path,
        stroke_color: str,
    ) -> None:
        """
        Write pre-generated path strings to an SVG file.

        Unlike write_svg which takes geometry, this method takes
        ready-to-use SVG path 'd' attribute strings.

        Args:
            path_strings: List of SVG path 'd' attribute strings.
            filepath: Output file path.
            stroke_color: CSS color for the stroke.
        """
        filepath = Path(filepath) if isinstance(filepath, str) else filepath
        filepath.parent.mkdir(parents=True, exist_ok=True)

        svg_lines = [
            f'<svg version="1.1" width="{self._width}" height="{self._height}" '
            f'xmlns="http://www.w3.org/2000/svg">',
            "",
        ]

        for d in path_strings:
            svg_lines.append(
                f'<path d="{d}" stroke="{stroke_color}" '
                f'stroke-width="{self._stroke_width}" fill="none" />'
            )

        svg_lines.append("</svg>")

        filepath.write_text("\n".join(svg_lines))
