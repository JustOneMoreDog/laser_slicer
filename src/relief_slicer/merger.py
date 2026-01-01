"""
Artifact merger module for combining depth maps and SVG paths.

This module provides functionality to merge raster depth maps (PNG) and
vector cut/score paths (SVG) into a single manufacturing-ready SVG file
scaled to real-world millimeters.
"""

from __future__ import annotations

import base64
import math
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

    def merge_all_slices(
        self,
        merged_slices_dir: Path,
        output_path: Path,
        material_width_mm: float = 290.0,
        material_height_mm: float = 290.0,
        padding_mm: float = 1.0,
    ) -> None:
        """
        Combine all merged slice SVGs into a single production SVG.

        Arranges all slices in a grid layout that fits within the material
        dimensions, with specified padding between each slice.

        Args:
            merged_slices_dir: Directory containing the merged slice SVGs.
            output_path: Path for the final combined SVG.
            material_width_mm: Width of the material in millimeters.
            material_height_mm: Height of the material in millimeters.
            padding_mm: Padding between slices in millimeters.
        """
        # Find all merged slice SVGs
        slice_files = sorted(merged_slices_dir.glob("slice_*.svg"))

        if not slice_files:
            print("  [Final Merge] No slice files found to merge.")
            return

        # Calculate grid layout
        slice_width_mm = self._width_mm
        slice_height_mm = self._height_mm

        # Calculate how many slices fit per row/column
        cols = int((material_width_mm + padding_mm) // (slice_width_mm + padding_mm))
        cols = max(1, cols)  # At least 1 column

        rows = math.ceil(len(slice_files) / cols)

        # Calculate actual dimensions needed
        actual_width_mm = cols * slice_width_mm + (cols - 1) * padding_mm
        actual_height_mm = rows * slice_height_mm + (rows - 1) * padding_mm

        # Warn if it doesn't fit
        if actual_width_mm > material_width_mm or actual_height_mm > material_height_mm:
            print(
                f"  [Final Merge] Warning: Content ({actual_width_mm:.1f}mm x {actual_height_mm:.1f}mm) "
                f"exceeds material ({material_width_mm:.1f}mm x {material_height_mm:.1f}mm)"
            )

        # Build the combined SVG
        svg_content = self._build_combined_svg(
            slice_files=slice_files,
            slice_width_mm=slice_width_mm,
            slice_height_mm=slice_height_mm,
            material_width_mm=material_width_mm,
            material_height_mm=material_height_mm,
            padding_mm=padding_mm,
            cols=cols,
        )

        # Save to disk
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(svg_content)

        print(f"  [Final Merge] Combined {len(slice_files)} slices into {output_path}")
        print(f"  [Final Merge] Layout: {cols} columns x {rows} rows")

    def _build_combined_svg(
        self,
        slice_files: list[Path],
        slice_width_mm: float,
        slice_height_mm: float,
        material_width_mm: float,
        material_height_mm: float,
        padding_mm: float,
        cols: int,
    ) -> str:
        """
        Build the combined SVG content with all slices arranged in a grid.

        Args:
            slice_files: List of paths to slice SVG files.
            slice_width_mm: Width of each slice in mm.
            slice_height_mm: Height of each slice in mm.
            material_width_mm: Total material width in mm.
            material_height_mm: Total material height in mm.
            padding_mm: Padding between slices in mm.
            cols: Number of columns in the grid.

        Returns:
            Complete SVG file content as a string.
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
        ]

        for idx, slice_file in enumerate(slice_files):
            row = idx // cols
            col = idx % cols

            x_offset = col * (slice_width_mm + padding_mm)
            y_offset = row * (slice_height_mm + padding_mm)

            # Read and embed the slice SVG content
            slice_content = self._extract_svg_content(slice_file)

            svg_lines.append(
                f'  <g id="slice_{idx:03d}" transform="translate({x_offset:.2f}, {y_offset:.2f})">'
            )
            svg_lines.append(
                f'    <svg width="{slice_width_mm:.2f}" height="{slice_height_mm:.2f}" '
                f'viewBox="0 0 {self._width_px} {self._height_px}">'
            )
            svg_lines.extend(slice_content)
            svg_lines.append("    </svg>")
            svg_lines.append("  </g>")
            svg_lines.append("")

        svg_lines.append("</svg>")

        return "\n".join(svg_lines)

    def _extract_svg_content(self, filepath: Path) -> list[str]:
        """
        Extract the inner content from an SVG file (groups only).

        Args:
            filepath: Path to the SVG file.

        Returns:
            List of lines containing the SVG groups (Engrave, Score, Cut).
        """
        if not filepath.exists():
            return []

        content = filepath.read_text()
        lines = []

        # Extract content between <svg> and </svg>, excluding the svg tags
        in_content = False
        for line in content.split("\n"):
            if "<g id=" in line:
                in_content = True
            if in_content:
                # Indent the content
                lines.append("      " + line.strip())
            if "</g>" in line and in_content:
                # Check if this closes a main group (Engrave, Score, or Cut)
                pass  # Keep going, we want all groups

        # Find all group content using regex for cleaner extraction
        group_pattern = re.compile(r'(<g id="(?:Engrave|Score|Cut)".*?</g>)', re.DOTALL)
        matches = group_pattern.findall(content)

        result_lines = []
        for match in matches:
            for line in match.split("\n"):
                result_lines.append("      " + line.strip())

        return result_lines

    def build_unified_svg(
        self,
        png_dir: Path,
        cutout_dir: Path,
        detail_dir: Path,
        output_path: Path,
        material_width_mm: float = 290.0,
        material_height_mm: float = 290.0,
        padding_mm: float = 2.0,
        global_bounds_px: tuple[int, int, int, int] | None = None,
        slice_bounds_list: list[tuple[int, int, int, int] | None] | None = None,
    ) -> None:
        """
        Build a unified SVG directly from source data with pre-transformed coordinates.

        This method creates a flat SVG (no nested SVG elements) by reading the source
        PNG, cutout SVG, and detail SVG files, transforming all coordinates from pixels
        to millimeters, and positioning each slice in a grid layout.

        Each slice uses the global bounds for width (consistent alignment) but its own
        bounds for height (minimizing material usage).

        Args:
            png_dir: Directory containing depth map PNGs (slice_XXX.png).
            cutout_dir: Directory containing cutout SVGs (cut_XXX.svg).
            detail_dir: Directory containing detail/score SVGs (score_XXX.svg).
            output_path: Path for the final unified SVG.
            material_width_mm: Width of the material in millimeters.
            material_height_mm: Height of the material in millimeters.
            padding_mm: Padding between slices in millimeters.
            global_bounds_px: Optional global (x_min, y_min, x_max, y_max) bounds in pixels.
                             Used for slice width calculation.
            slice_bounds_list: Optional list of per-slice (x_min, y_min, x_max, y_max) bounds.
                              Used for individual slice height calculations.
        """
        # Find all source files (using actual naming convention from CLI)
        png_files = sorted(png_dir.glob("engrave_*.png"))
        cutout_files = sorted(cutout_dir.glob("cut_*.svg"))
        detail_files = sorted(detail_dir.glob("score_*.svg"))

        num_slices = len(png_files)
        if num_slices == 0:
            print("  [Unified SVG] No source files found.")
            return

        # Validate we have matching files
        if len(cutout_files) != num_slices or len(detail_files) != num_slices:
            print(
                f"  [Unified SVG] Warning: Mismatched file counts - "
                f"PNGs: {num_slices}, Cutouts: {len(cutout_files)}, Details: {len(detail_files)}"
            )

        # Calculate effective slice dimensions based on content bounds
        # Pixel to mm scale factor
        px_to_mm = self._width_mm / self._width_px

        # Frame padding (must match converter.py values)
        frame_thickness_mm = 2.0
        static_padding_mm = 5.0
        total_padding_mm = frame_thickness_mm + static_padding_mm
        padding_px = total_padding_mm / px_to_mm

        # Calculate global bounds (width and bottom y_max - same for all slices)
        if global_bounds_px is not None:
            global_x_min, _, global_x_max, global_y_max = global_bounds_px
            global_width_px = global_x_max - global_x_min
            slice_width_mm = (global_width_px * px_to_mm) + (2 * total_padding_mm)
            # Effective X region (same for all slices)
            eff_x_min = max(0, global_x_min - padding_px)
            eff_width_px = global_width_px + (2 * padding_px)
            # Bottom Y bound (same for all slices - this is the alignment edge)
            eff_y_max = min(self._height_px, global_y_max + padding_px)
        else:
            global_x_min = 0
            global_width_px = self._width_px
            slice_width_mm = self._width_mm
            eff_x_min = 0
            eff_width_px = self._width_px
            eff_y_max = self._height_px
            global_y_max = self._height_px

        print(f"  [Unified SVG] Slice width: {slice_width_mm:.2f}mm")

        # Calculate per-slice heights and effective bounds
        # Bottom (y_max) is consistent, only top (y_min) varies per slice
        slice_info: list[dict] = []
        for idx in range(num_slices):
            if (
                slice_bounds_list
                and idx < len(slice_bounds_list)
                and slice_bounds_list[idx]
            ):
                _, slice_y_min, _, _ = slice_bounds_list[idx]
                # Height is from slice's y_min to global y_max (bottom stays aligned)
                height_px = global_y_max - slice_y_min
                height_mm = (height_px * px_to_mm) + (2 * total_padding_mm)
                eff_y_min = max(0, slice_y_min - padding_px)
                eff_height_px = eff_y_max - eff_y_min
            elif global_bounds_px is not None:
                _, global_y_min, _, _ = global_bounds_px
                height_px = global_y_max - global_y_min
                height_mm = (height_px * px_to_mm) + (2 * total_padding_mm)
                eff_y_min = max(0, global_y_min - padding_px)
                eff_height_px = eff_y_max - eff_y_min
            else:
                height_mm = self._height_mm
                eff_y_min = 0
                eff_height_px = self._height_px

            slice_info.append(
                {
                    "height_mm": height_mm,
                    "eff_x_min": eff_x_min,
                    "eff_y_min": eff_y_min,
                    "eff_width_px": eff_width_px,
                    "eff_height_px": eff_height_px,
                }
            )

        # Since slices have different heights, we need column-based layout
        # Calculate how many columns fit
        cols = int((material_width_mm + padding_mm) // (slice_width_mm + padding_mm))
        cols = max(1, cols)

        # Calculate Y positions for each slice (stacking vertically per column)
        col_y_positions = [0.0] * cols  # Track current Y position in each column
        slice_positions: list[tuple[float, float]] = []  # (x, y) for each slice

        for idx in range(num_slices):
            # Find the column with the smallest current height
            col = min(range(cols), key=lambda c: col_y_positions[c])
            x_offset = col * (slice_width_mm + padding_mm)
            y_offset = col_y_positions[col]

            slice_positions.append((x_offset, y_offset))

            # Update column height
            col_y_positions[col] += slice_info[idx]["height_mm"] + padding_mm

        max_height_used = max(col_y_positions)
        print(
            f"  [Unified SVG] Layout: {cols} columns, max height: {max_height_used:.2f}mm"
        )

        # Build the unified SVG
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
        # For images, we need to clip to the effective region using SVG viewBox on a nested image
        for idx, png_file in enumerate(png_files):
            grid_x_offset, grid_y_offset = slice_positions[idx]
            info = slice_info[idx]

            png_base64 = self._load_png_as_base64(png_file)
            if png_base64:
                # Use nested SVG to crop to effective region
                svg_lines.append(
                    f'    <svg x="{grid_x_offset:.2f}" y="{grid_y_offset:.2f}" '
                    f'width="{slice_width_mm:.2f}" height="{info["height_mm"]:.2f}" '
                    f'viewBox="{info["eff_x_min"]:.1f} {info["eff_y_min"]:.1f} '
                    f'{info["eff_width_px"]:.1f} {info["eff_height_px"]:.1f}" '
                    f'preserveAspectRatio="none">'
                )
                svg_lines.append(
                    f'      <image width="{self._width_px}" height="{self._height_px}" '
                    f'href="data:image/png;base64,{png_base64}" />'
                )
                svg_lines.append("    </svg>")

        svg_lines.append("  </g>")
        svg_lines.append("")
        svg_lines.append('  <g id="Score">')

        # Add all score/detail paths with transformed coordinates
        for idx, detail_file in enumerate(detail_files):
            grid_x_offset, grid_y_offset = slice_positions[idx]
            info = slice_info[idx]

            # Scale factors based on this slice's effective region
            px_to_mm_x = slice_width_mm / info["eff_width_px"]
            px_to_mm_y = info["height_mm"] / info["eff_height_px"]

            transformed_paths = self._transform_paths_to_mm(
                detail_file,
                px_to_mm_x,
                px_to_mm_y,
                grid_x_offset,
                grid_y_offset,
                info["eff_x_min"],
                info["eff_y_min"],
            )
            for path_data in transformed_paths:
                svg_lines.append(f'    <path class="score" d="{path_data}" />')

        svg_lines.append("  </g>")
        svg_lines.append("")
        svg_lines.append('  <g id="Cut">')

        # Add all cut paths with transformed coordinates
        for idx, cutout_file in enumerate(cutout_files):
            grid_x_offset, grid_y_offset = slice_positions[idx]
            info = slice_info[idx]

            # Scale factors based on this slice's effective region
            px_to_mm_x = slice_width_mm / info["eff_width_px"]
            px_to_mm_y = info["height_mm"] / info["eff_height_px"]

            transformed_paths = self._transform_paths_to_mm(
                cutout_file,
                px_to_mm_x,
                px_to_mm_y,
                grid_x_offset,
                grid_y_offset,
                info["eff_x_min"],
                info["eff_y_min"],
            )
            for path_data in transformed_paths:
                svg_lines.append(f'    <path class="cut" d="{path_data}" />')

        svg_lines.append("  </g>")
        svg_lines.append("</svg>")

        # Save to disk
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("\n".join(svg_lines))

        print(f"  [Unified SVG] Built from source data: {output_path}")
        print(f"  [Unified SVG] {num_slices} slices in {cols} columns")

    def _transform_paths_to_mm(
        self,
        svg_file: Path,
        px_to_mm_x: float,
        px_to_mm_y: float,
        x_offset: float,
        y_offset: float,
        px_origin_x: float = 0.0,
        px_origin_y: float = 0.0,
    ) -> list[str]:
        """
        Extract paths from an SVG and transform coordinates from pixels to mm.

        Args:
            svg_file: Path to the source SVG file.
            px_to_mm_x: Scale factor for X coordinates (mm/px).
            px_to_mm_y: Scale factor for Y coordinates (mm/px).
            x_offset: X offset for grid positioning in mm.
            y_offset: Y offset for grid positioning in mm.
            px_origin_x: X origin offset in pixels (content bounds x_min).
            px_origin_y: Y origin offset in pixels (content bounds y_min).

        Returns:
            List of transformed path 'd' attribute strings.
        """
        if not svg_file.exists():
            return []

        content = svg_file.read_text()
        path_data_list = re.findall(r'd="([^"]+)"', content)

        transformed_paths = []
        for path_data in path_data_list:
            transformed = self._transform_path_data(
                path_data,
                px_to_mm_x,
                px_to_mm_y,
                x_offset,
                y_offset,
                px_origin_x,
                px_origin_y,
            )
            transformed_paths.append(transformed)

        return transformed_paths

    def _transform_path_data(
        self,
        path_data: str,
        px_to_mm_x: float,
        px_to_mm_y: float,
        x_offset: float,
        y_offset: float,
        px_origin_x: float = 0.0,
        px_origin_y: float = 0.0,
    ) -> str:
        """
        Transform a single SVG path 'd' attribute from pixels to mm coordinates.

        Parses the path commands and transforms all coordinate values.

        Args:
            path_data: The original path 'd' attribute string.
            px_to_mm_x: Scale factor for X coordinates (mm/px).
            px_to_mm_y: Scale factor for Y coordinates (mm/px).
            x_offset: X offset for grid positioning in mm.
            y_offset: Y offset for grid positioning in mm.
            px_origin_x: X origin offset in pixels (content bounds x_min).
            px_origin_y: Y origin offset in pixels (content bounds y_min).

        Returns:
            Transformed path 'd' attribute string.
        """
        # Parse the path data - split on commands while keeping them
        # SVG path commands: M, L, H, V, C, S, Q, T, A, Z (and lowercase)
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
                # This is coordinate data - parse and transform
                coords = self._parse_coordinates(token)
                transformed = self._transform_coordinates(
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

    def _parse_coordinates(self, coord_str: str) -> list[float]:
        """
        Parse a string of coordinates into a list of floats.

        Args:
            coord_str: String containing space or comma-separated coordinates.

        Returns:
            List of coordinate values as floats.
        """
        # Split on whitespace and commas, filter empty strings
        parts = re.split(r"[\s,]+", coord_str.strip())
        return [float(p) for p in parts if p]

    def _transform_coordinates(
        self,
        coords: list[float],
        command: str | None,
        px_to_mm_x: float,
        px_to_mm_y: float,
        x_offset: float,
        y_offset: float,
        px_origin_x: float = 0.0,
        px_origin_y: float = 0.0,
    ) -> str:
        """
        Transform coordinate values based on the SVG command type.

        Args:
            coords: List of coordinate values.
            command: The SVG path command (M, L, etc.).
            px_to_mm_x: Scale factor for X coordinates.
            px_to_mm_y: Scale factor for Y coordinates.
            x_offset: X offset in mm.
            y_offset: Y offset in mm.
            px_origin_x: X origin offset in pixels (content bounds x_min).
            px_origin_y: Y origin offset in pixels (content bounds y_min).

        Returns:
            Transformed coordinates as a string.
        """
        if not coords or not command:
            return ""

        # Handle different command types
        # Uppercase = absolute, lowercase = relative
        is_relative = command.islower()
        cmd_type = command.upper()

        transformed = []

        if cmd_type == "H":
            # Horizontal line - only X coordinates
            for x in coords:
                if is_relative:
                    transformed.append(f"{x * px_to_mm_x:.2f}")
                else:
                    transformed.append(
                        f"{(x - px_origin_x) * px_to_mm_x + x_offset:.2f}"
                    )

        elif cmd_type == "V":
            # Vertical line - only Y coordinates
            for y in coords:
                if is_relative:
                    transformed.append(f"{y * px_to_mm_y:.2f}")
                else:
                    transformed.append(
                        f"{(y - px_origin_y) * px_to_mm_y + y_offset:.2f}"
                    )

        elif cmd_type == "Z":
            # Close path - no coordinates
            pass

        else:
            # M, L, C, S, Q, T, A - pairs of X,Y coordinates
            # (A is more complex but we'll handle the coordinate pairs)
            i = 0
            while i < len(coords) - 1:
                x = coords[i]
                y = coords[i + 1]

                if is_relative:
                    transformed.append(f"{x * px_to_mm_x:.2f}")
                    transformed.append(f"{y * px_to_mm_y:.2f}")
                else:
                    transformed.append(
                        f"{(x - px_origin_x) * px_to_mm_x + x_offset:.2f}"
                    )
                    transformed.append(
                        f"{(y - px_origin_y) * px_to_mm_y + y_offset:.2f}"
                    )

                i += 2

            # Handle any remaining single coordinate (shouldn't happen normally)
            if i < len(coords):
                transformed.append(f"{coords[i]:.2f}")

        return " ".join(transformed)
