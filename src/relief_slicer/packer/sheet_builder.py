"""
SVG sheet builder for packed slices.

This module generates SVG documents for material sheets containing
packed slices, with proper coordinate transformation from pixels to mm.
"""

from __future__ import annotations

import re
from pathlib import Path

from relief_slicer.packer.types import PackedSheet, PackedSlice


def build_sheet_svg(
    sheet: PackedSheet,
    material_width_mm: float,
    material_height_mm: float,
    canvas_width_px: int,
    canvas_height_px: int,
) -> str:
    """
    Build an SVG document for a packed sheet.

    Creates a production-ready SVG with all slices positioned according
    to the packing results. The SVG uses mm units for proper scaling
    in laser cutting software.

    Args:
        sheet: The packed sheet containing positioned slices.
        material_width_mm: Width of the material in millimeters.
        material_height_mm: Height of the material in millimeters.
        canvas_width_px: Original canvas width in pixels.
        canvas_height_px: Original canvas height in pixels.

    Returns:
        Complete SVG document as a string.
    """
    svg_lines = [
        '<?xml version="1.0" encoding="UTF-8" standalone="no"?>',
        f'<svg width="{material_width_mm:.2f}mm" height="{material_height_mm:.2f}mm" '
        f'viewBox="0 0 {material_width_mm} {material_height_mm}" '
        f'xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">',
        "  <defs>",
        "    <style>",
        "      .cut { fill: none; stroke: red; stroke-width: 0.1px; }",
        "      .score { fill: none; stroke: blue; stroke-width: 0.1px; }",
        "    </style>",
        "  </defs>",
        "",
        '  <g id="Engrave">',
    ]

    # Add all depth map images
    for packed_slice in sheet.slices:
        _add_engrave_image(svg_lines, packed_slice, canvas_width_px, canvas_height_px)

    svg_lines.append("  </g>")
    svg_lines.append("")
    svg_lines.append('  <g id="Score">')

    # Add all score/detail paths
    for packed_slice in sheet.slices:
        _add_score_paths(svg_lines, packed_slice, canvas_width_px, canvas_height_px)

    svg_lines.append("  </g>")
    svg_lines.append("")
    svg_lines.append('  <g id="Cut">')

    # Add all cut paths
    for packed_slice in sheet.slices:
        _add_cut_paths(svg_lines, packed_slice, canvas_width_px, canvas_height_px)

    svg_lines.append("  </g>")
    svg_lines.append("</svg>")

    return "\n".join(svg_lines)


def _add_engrave_image(
    svg_lines: list[str],
    packed_slice: PackedSlice,
    canvas_width_px: int,
    canvas_height_px: int,
) -> None:
    """Add the engrave image for a slice to the SVG."""
    slice_data = packed_slice.slice_data
    x_offset = packed_slice.x_mm
    y_offset = packed_slice.y_mm

    # Content and frame bounds in pixels
    content = slice_data.content_bounds
    frame = slice_data.frame_bounds

    if not slice_data.png_base64:
        return

    # Calculate where the content sits within the frame
    # The PNG should be offset from the frame origin by the frame padding
    content_offset_x_mm = (
        (content.x_min - frame.x_min) / frame.width * slice_data.framed_width_mm
    )
    content_offset_y_mm = (
        (content.y_min - frame.y_min) / frame.height * slice_data.framed_height_mm
    )

    # Use nested SVG to crop to content region
    svg_lines.append(
        f'    <svg x="{x_offset + content_offset_x_mm:.2f}" y="{y_offset + content_offset_y_mm:.2f}" '
        f'width="{slice_data.content_width_mm:.2f}" height="{slice_data.content_height_mm:.2f}" '
        f'viewBox="{content.x_min:.1f} {content.y_min:.1f} '
        f'{content.width:.1f} {content.height:.1f}" '
        f'preserveAspectRatio="none">'
    )
    svg_lines.append(
        f'      <image width="{canvas_width_px}" height="{canvas_height_px}" '
        f'href="data:image/png;base64,{slice_data.png_base64}" />'
    )
    svg_lines.append("    </svg>")


def _add_score_paths(
    svg_lines: list[str],
    packed_slice: PackedSlice,
    canvas_width_px: int,
    canvas_height_px: int,
) -> None:
    """Add the score/detail paths for a slice to the SVG."""
    slice_data = packed_slice.slice_data
    x_offset = packed_slice.x_mm
    y_offset = packed_slice.y_mm

    # Frame bounds for transformation
    frame = slice_data.frame_bounds

    # Scale factors - transform from frame pixel coordinates to mm
    px_to_mm_x = slice_data.framed_width_mm / frame.width
    px_to_mm_y = slice_data.framed_height_mm / frame.height

    for path_data in slice_data.detail_paths:
        transformed = _transform_path_data(
            path_data,
            px_to_mm_x,
            px_to_mm_y,
            x_offset,
            y_offset,
            frame.x_min,
            frame.y_min,
        )
        svg_lines.append(f'    <path class="score" d="{transformed}" />')


def _add_cut_paths(
    svg_lines: list[str],
    packed_slice: PackedSlice,
    canvas_width_px: int,
    canvas_height_px: int,
) -> None:
    """Add the cut paths for a slice to the SVG."""
    slice_data = packed_slice.slice_data
    x_offset = packed_slice.x_mm
    y_offset = packed_slice.y_mm

    # Frame bounds for transformation
    frame = slice_data.frame_bounds

    # Scale factors - transform from frame pixel coordinates to mm
    px_to_mm_x = slice_data.framed_width_mm / frame.width
    px_to_mm_y = slice_data.framed_height_mm / frame.height

    for path_data in slice_data.cut_paths:
        transformed = _transform_path_data(
            path_data,
            px_to_mm_x,
            px_to_mm_y,
            x_offset,
            y_offset,
            frame.x_min,
            frame.y_min,
        )
        svg_lines.append(f'    <path class="cut" d="{transformed}" />')


def _transform_path_data(
    path_data: str,
    px_to_mm_x: float,
    px_to_mm_y: float,
    x_offset: float,
    y_offset: float,
    px_origin_x: float = 0.0,
    px_origin_y: float = 0.0,
) -> str:
    """
    Transform SVG path coordinates from pixels to mm.

    Args:
        path_data: The original path 'd' attribute string.
        px_to_mm_x: Scale factor for X coordinates (mm/px).
        px_to_mm_y: Scale factor for Y coordinates (mm/px).
        x_offset: X offset for positioning in mm.
        y_offset: Y offset for positioning in mm.
        px_origin_x: X origin offset in pixels.
        px_origin_y: Y origin offset in pixels.

    Returns:
        Transformed path 'd' attribute string.
    """
    # Parse path data - split on commands while keeping them
    tokens = re.split(r"([MLHVCSQTAZmlhvcsqtaz])", path_data)

    result = []
    current_cmd = None

    for token in tokens:
        token = token.strip()
        if not token:
            continue

        if re.match(r"^[MLHVCSQTAZmlhvcsqtaz]$", token):
            current_cmd = token
            result.append(token)
        else:
            coords = _parse_coordinates(token)
            transformed = _transform_coordinates(
                coords,
                current_cmd,
                px_to_mm_x,
                px_to_mm_y,
                x_offset,
                y_offset,
                px_origin_x,
                px_origin_y,
            )
            result.append(transformed)

    return " ".join(result)


def _parse_coordinates(coord_str: str) -> list[float]:
    """Parse coordinate string into list of floats."""
    parts = re.split(r"[\s,]+", coord_str.strip())
    return [float(p) for p in parts if p]


def _transform_coordinates(
    coords: list[float],
    command: str | None,
    px_to_mm_x: float,
    px_to_mm_y: float,
    x_offset: float,
    y_offset: float,
    px_origin_x: float,
    px_origin_y: float,
) -> str:
    """Transform coordinates based on SVG command type."""
    if not coords or not command:
        return ""

    is_relative = command.islower()
    cmd_type = command.upper()

    transformed = []

    if cmd_type == "H":
        # Horizontal line - only X coordinates
        for x in coords:
            if is_relative:
                transformed.append(f"{x * px_to_mm_x:.2f}")
            else:
                transformed.append(f"{(x - px_origin_x) * px_to_mm_x + x_offset:.2f}")

    elif cmd_type == "V":
        # Vertical line - only Y coordinates
        for y in coords:
            if is_relative:
                transformed.append(f"{y * px_to_mm_y:.2f}")
            else:
                transformed.append(f"{(y - px_origin_y) * px_to_mm_y + y_offset:.2f}")

    elif cmd_type == "Z":
        # Close path - no coordinates
        pass

    else:
        # M, L, C, S, Q, T, A - pairs of X,Y coordinates
        i = 0
        while i < len(coords) - 1:
            x = coords[i]
            y = coords[i + 1]

            if is_relative:
                transformed.append(f"{x * px_to_mm_x:.2f}")
                transformed.append(f"{y * px_to_mm_y:.2f}")
            else:
                transformed.append(f"{(x - px_origin_x) * px_to_mm_x + x_offset:.2f}")
                transformed.append(f"{(y - px_origin_y) * px_to_mm_y + y_offset:.2f}")

            i += 2

        if i < len(coords):
            transformed.append(f"{coords[i]:.2f}")

    return " ".join(transformed)


def save_sheet_svg(
    sheet: PackedSheet,
    output_path: Path,
    material_width_mm: float,
    material_height_mm: float,
    canvas_width_px: int,
    canvas_height_px: int,
) -> None:
    """
    Build and save an SVG for a packed sheet.

    Args:
        sheet: The packed sheet to render.
        output_path: Path to save the SVG file.
        material_width_mm: Width of the material in mm.
        material_height_mm: Height of the material in mm.
        canvas_width_px: Original canvas width in pixels.
        canvas_height_px: Original canvas height in pixels.
    """
    svg_content = build_sheet_svg(
        sheet, material_width_mm, material_height_mm, canvas_width_px, canvas_height_px
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(svg_content)

    print(f"  [Sheet {sheet.bin_index:03d}] Saved to {output_path}")
