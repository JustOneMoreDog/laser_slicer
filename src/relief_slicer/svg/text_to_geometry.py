"""
Convert text strings to Shapely geometries using matplotlib.

This module provides functionality to convert text (like slice numbers)
into vector paths that can be scored or cut by a laser.
"""

from __future__ import annotations

from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from shapely.geometry import LineString

# matplotlib path codes
MOVETO = 1
LINETO = 2
CURVE3 = 3  # Quadratic bezier
CURVE4 = 4  # Cubic bezier
CLOSEPOLY = 79


def text_to_linestrings(
    text: str,
    x: float,
    y: float,
    size_px: float = 25.0,
    font_family: str = "monospace",
    anchor: str = "top-right",
) -> list[LineString]:
    """
    Convert text to a list of Shapely LineStrings.

    The text is rendered using matplotlib's TextPath and converted to
    LineString geometries suitable for laser scoring.

    Args:
        text: The text to convert (e.g., "01", "12").
        x: X position for anchor point.
        y: Y position for anchor point.
        size_px: Font size in pixels.
        font_family: Font family name (default "monospace" for consistent width).
        anchor: Anchor point - "top-right", "top-left", "bottom-right", "bottom-left".

    Returns:
        List of LineStrings representing the text outline.
    """
    fp = FontProperties(family=font_family, size=size_px)
    path = TextPath((0, 0), text, prop=fp)

    vertices = path.vertices
    codes = path.codes

    if len(vertices) == 0:
        return []

    # Get bounding box for positioning
    text_x_min = vertices[:, 0].min()
    text_x_max = vertices[:, 0].max()
    text_y_max = vertices[:, 1].max()

    # Calculate offset based on anchor
    # Note: matplotlib Y increases upward, SVG Y increases downward
    # We need to flip Y and position correctly
    if anchor == "top-right":
        x_offset = x - text_x_max
        # For top anchor: top of text (text_y_max in matplotlib) should be at y in SVG
    elif anchor == "top-left":
        x_offset = x - text_x_min
    elif anchor == "bottom-right":
        x_offset = x - text_x_max
    elif anchor == "bottom-left":
        x_offset = x - text_x_min
    else:
        raise ValueError(f"Unknown anchor: {anchor}")

    linestrings: list[LineString] = []
    current_points: list[tuple[float, float]] = []

    for vertex, code in zip(vertices, codes):
        # Transform coordinates
        px = vertex[0] + x_offset
        # Flip Y axis: SVG y = y_anchor + (text_y_max - matplotlib_y)
        # This puts the top of the text at y_anchor
        py = y + (text_y_max - vertex[1])

        if code == MOVETO:
            # Start new path segment
            if len(current_points) >= 2:
                linestrings.append(LineString(current_points))
            current_points = [(px, py)]

        elif code == LINETO:
            current_points.append((px, py))

        elif code in (CURVE3, CURVE4):
            # Approximate bezier curves as line segments
            # For simple text display, this is usually sufficient
            current_points.append((px, py))

        elif code == CLOSEPOLY:
            # Close the path
            if current_points and len(current_points) >= 2:
                # Add closing segment back to start
                current_points.append(current_points[0])
                linestrings.append(LineString(current_points))
            current_points = []

    # Don't forget the last segment if not closed
    if len(current_points) >= 2:
        linestrings.append(LineString(current_points))

    return linestrings


def slice_number_to_paths(
    slice_index: int,
    frame_x_min: float,
    frame_x_max: float,
    frame_y_min: float,
    frame_thickness_px: float,
    padding_ratio: float = 0.3,
    size_ratio: float = 0.5,
    mirror: bool = False,
) -> list[str]:
    """
    Generate SVG path strings for a slice number positioned on the frame.

    Args:
        slice_index: The slice index (0-based internally, displayed as-is).
        frame_x_min: Left edge X coordinate of the frame.
        frame_x_max: Right edge X coordinate of the frame.
        frame_y_min: Top edge Y coordinate of the frame.
        frame_thickness_px: Frame thickness in pixels (used for sizing/positioning).
        padding_ratio: Padding around text as ratio of frame thickness (0.0-1.0).
        size_ratio: Text size as ratio of frame thickness (0.0-1.0).
        mirror: If True, position text on right pillar instead of left.

    Returns:
        List of SVG path 'd' attribute strings.
    """
    # Display number (0-padded, 2 digits)
    text = f"{slice_index:02d}"

    # Position on the pillar of the frame, below the top bar
    # Mirror swaps which side has the structural pillar
    mirrored_padding_ratio = 1.0 - padding_ratio
    padding = frame_thickness_px * (mirrored_padding_ratio if mirror else padding_ratio)
    x = (frame_x_max - padding) if mirror else (frame_x_min + padding)
    y = frame_y_min + padding  # Below the top bar

    # Size relative to frame thickness
    size_px = frame_thickness_px * size_ratio

    linestrings = text_to_linestrings(
        text=text,
        x=x,
        y=y,
        size_px=size_px,
        font_family="monospace",
        anchor="top-left",
    )

    # Convert LineStrings to SVG path 'd' strings
    paths: list[str] = []
    for ls in linestrings:
        coords = list(ls.coords)
        if len(coords) < 2:
            continue

        # Build path string
        d = f"M {coords[0][0]:.2f} {coords[0][1]:.2f} "
        for x_coord, y_coord in coords[1:]:
            d += f"L {x_coord:.2f} {y_coord:.2f} "
        paths.append(d)

    return paths
