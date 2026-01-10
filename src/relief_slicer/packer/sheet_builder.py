"""
SVG sheet builder for packed slices.

This module generates SVG documents for material sheets containing
packed slices, with proper coordinate transformation from pixels to mm.
"""

from __future__ import annotations

import re
from pathlib import Path

from relief_slicer.logging_config import get_logger
from relief_slicer.packer.types import PackedSheet, PackedSlice

logger = get_logger(__name__)


def build_sheet_svg(
    sheet: PackedSheet,
    material_width_mm: float,
    material_height_mm: float,
    canvas_width_px: int,
    canvas_height_px: int,
    padding_mm: float,
    merged_slices_dir: Path | None = None,
) -> str:
    """
    Build an SVG document for a packed sheet.

    Creates a production-ready SVG with all slices positioned according
    to the packing results. The SVG uses mm units for proper scaling
    in laser cutting software.

    Structure: AllSlices -> Slice_XXX -> Engrave/Score/Cut
    This allows ungrouping in vector editors to access individual slices.

    Args:
        sheet: The packed sheet containing positioned slices.
        material_width_mm: Width of the material in millimeters.
        material_height_mm: Height of the material in millimeters.
        canvas_width_px: Original canvas width in pixels.
        canvas_height_px: Original canvas height in pixels.
        padding_mm: Padding around slices in mm.
        merged_slices_dir: If provided, save individual slice SVGs to this directory.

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
        '  <g id="AllSlices">',
    ]

    # Add each slice as its own group with Engrave/Score/Cut subgroups
    for packed_slice in sheet.slices:
        slice_index = packed_slice.slice_data.index

        # Get the SVG elements for this slice (includes group tags)
        engrave_lines = _get_engrave_group(
            packed_slice, canvas_width_px, canvas_height_px
        )
        score_lines = _get_score_group(packed_slice, canvas_width_px, canvas_height_px)
        cut_lines = _get_cut_group(packed_slice, canvas_width_px, canvas_height_px)

        # Add to sheet SVG
        svg_lines.append(f'    <g id="Slice_{slice_index:03d}">')
        svg_lines.extend(f"      {line}" for line in engrave_lines)
        svg_lines.extend(f"      {line}" for line in score_lines)
        svg_lines.extend(f"      {line}" for line in cut_lines)
        svg_lines.append("    </g>")

        # Optionally save merged slice SVG
        if merged_slices_dir is not None:
            merged_svg = _build_debug_merged_slice_svg(
                packed_slice, engrave_lines, score_lines, cut_lines, padding_mm
            )
            slice_path = merged_slices_dir / f"slice_{slice_index:03d}.svg"
            slice_path.write_text(merged_svg)

    svg_lines.append("  </g>")
    svg_lines.append("</svg>")

    return "\n".join(svg_lines)


def _build_debug_merged_slice_svg(
    packed_slice: PackedSlice,
    engrave_lines: list[str],
    score_lines: list[str],
    cut_lines: list[str],
    padding_mm: float,
) -> str:
    """
    Build an SVG document for a debug merged slice.

    Creates an SVG by "zooming in" on the slice's position within the sheet
    coordinate system. The viewBox is set to frame just this slice with
    padding around it.

    Args:
        packed_slice: The packed slice to render.
        engrave_lines: Pre-computed engrave SVG elements (includes group tags).
        score_lines: Pre-computed score path SVG elements (includes group tags).
        cut_lines: Pre-computed cut path SVG elements (includes group tags).
        padding_mm: Padding around the slice in mm.

    Returns:
        Complete SVG document as a string.
    """
    slice_data = packed_slice.slice_data

    # SVG dimensions include padding on all sides
    width_mm = slice_data.framed_width_mm + (2 * padding_mm)
    height_mm = slice_data.framed_height_mm + (2 * padding_mm)

    # ViewBox origin: shift back by padding to center the slice
    view_box_x = packed_slice.x_mm - padding_mm
    view_box_y = packed_slice.y_mm - padding_mm

    svg_lines = [
        '<?xml version="1.0" encoding="UTF-8" standalone="no"?>',
        f'<svg width="{width_mm:.2f}mm" height="{height_mm:.2f}mm" '
        f'viewBox="{view_box_x:.2f} {view_box_y:.2f} {width_mm:.2f} {height_mm:.2f}" '
        f'xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">',
        "  <defs>",
        "    <style>",
        "      .cut { fill: none; stroke: red; stroke-width: 0.1px; }",
        "      .score { fill: none; stroke: blue; stroke-width: 0.1px; }",
        "    </style>",
        "  </defs>",
        "",
        f'  <g id="Slice_{slice_data.index:03d}">',
    ]
    svg_lines.extend(f"    {line}" for line in engrave_lines)
    svg_lines.extend(f"    {line}" for line in score_lines)
    svg_lines.extend(f"    {line}" for line in cut_lines)
    svg_lines.append("  </g>")
    svg_lines.append("</svg>")

    return "\n".join(svg_lines)


def _get_engrave_group(
    packed_slice: PackedSlice,
    canvas_width_px: int,
    canvas_height_px: int,
) -> list[str]:
    """Get the engrave group SVG elements for a slice, including group tags."""
    slice_data = packed_slice.slice_data
    x_offset = packed_slice.x_mm
    y_offset = packed_slice.y_mm

    # Content and frame bounds in pixels
    content = slice_data.content_bounds
    frame = slice_data.outer_bounds

    if not slice_data.png_base64:
        return ['<g id="Engrave">', "</g>"]

    # Calculate where the content sits within the frame
    content_offset_x_mm = (
        (content.x_min - frame.x_min) / frame.width * slice_data.framed_width_mm
    )
    content_offset_y_mm = (
        (content.y_min - frame.y_min) / frame.height * slice_data.framed_height_mm
    )

    return [
        '<g id="Engrave">',
        f'  <svg x="{x_offset + content_offset_x_mm:.2f}" y="{y_offset + content_offset_y_mm:.2f}" '
        f'width="{slice_data.content_width_mm:.2f}" height="{slice_data.content_height_mm:.2f}" '
        f'viewBox="{content.x_min:.1f} {content.y_min:.1f} '
        f'{content.width:.1f} {content.height:.1f}" '
        f'preserveAspectRatio="none">',
        f'    <image width="{canvas_width_px}" height="{canvas_height_px}" '
        f'href="data:image/png;base64,{slice_data.png_base64}" />',
        "  </svg>",
        "</g>",
    ]


def _get_score_group(
    packed_slice: PackedSlice,
    canvas_width_px: int,
    canvas_height_px: int,
) -> list[str]:
    """Get the score group SVG elements for a slice, including group tags."""
    slice_data = packed_slice.slice_data
    x_offset = packed_slice.x_mm
    y_offset = packed_slice.y_mm

    frame = slice_data.outer_bounds
    px_to_mm_x = slice_data.framed_width_mm / frame.width
    px_to_mm_y = slice_data.framed_height_mm / frame.height

    lines = ['<g id="Score">']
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
        lines.append(f'  <path class="score" d="{transformed}" />')
    lines.append("</g>")
    return lines


def _get_cut_group(
    packed_slice: PackedSlice,
    canvas_width_px: int,
    canvas_height_px: int,
) -> list[str]:
    """Get the cut group SVG elements for a slice, including group tags."""
    slice_data = packed_slice.slice_data
    x_offset = packed_slice.x_mm
    y_offset = packed_slice.y_mm

    frame = slice_data.outer_bounds
    px_to_mm_x = slice_data.framed_width_mm / frame.width
    px_to_mm_y = slice_data.framed_height_mm / frame.height

    lines = ['<g id="Cut">']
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
        lines.append(f'  <path class="cut" d="{transformed}" />')
    lines.append("</g>")
    return lines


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
    padding_mm: float,
    merged_slices_dir: Path | None = None,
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
        padding_mm: Padding around slices in mm.
        merged_slices_dir: If provided, save merged slice SVGs to this directory.
    """
    svg_content = build_sheet_svg(
        sheet,
        material_width_mm,
        material_height_mm,
        canvas_width_px,
        canvas_height_px,
        padding_mm,
        merged_slices_dir,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(svg_content)

    logger.info("  [Sheet %03d] Saved to %s", sheet.bin_index, output_path)
