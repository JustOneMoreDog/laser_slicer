import base64
import os
import re


class ArtifactMerger:
    """
    Combines raster Depth Maps (PNG) and vector Cut/Score paths (SVG)
    into a single manufacturing-ready SVG file scaled to real-world millimeters.
    """

    def __init__(
        self, width_mm: float, height_mm: float, width_px: int, height_px: int
    ):
        self.width_mm = width_mm
        self.height_mm = height_mm
        self.width_px = width_px
        self.height_px = height_px

    def _load_png_as_base64(self, path: str) -> str:
        """Reads a PNG file and converts it to a base64 string for embedding."""
        if not os.path.exists(path):
            return ""
        with open(path, "rb") as f:
            data = f.read()
            return base64.b64encode(data).decode("utf-8")

    def _extract_paths_from_svg(self, path: str) -> list[str]:
        """Parses an SVG file and extracts the raw 'd' attributes from path elements."""
        if not os.path.exists(path):
            return []

        paths = []
        with open(path, "r") as f:
            content = f.read()
            # Regex to find standard path data d="..."
            # This works because our MeshToSvg class produces consistent output
            matches = re.findall(r'd="([^"]+)"', content)
            paths.extend(matches)
        return paths

    def merge(
        self, depth_path: str, cutout_path: str, detail_path: str, output_path: str
    ):
        # 1. Prepare Image Data (Base64 encoded)
        png_b64 = self._load_png_as_base64(depth_path)

        # 2. Prepare Vector Data (Raw paths)
        cut_paths = self._extract_paths_from_svg(cutout_path)
        detail_paths = self._extract_paths_from_svg(detail_path)

        # 3. Build the Master SVG
        # KEY TECHNIQUE: viewBox="0 0 {px} {px}" mapping to width="{mm}" height="{mm}"
        # This forces the vector software to scale the pixels to millimeters automatically.
        svg_lines = [
            f'<?xml version="1.0" encoding="UTF-8" standalone="no"?>',
            f'<svg width="{self.width_mm:.2f}mm" height="{self.height_mm:.2f}mm" viewBox="0 0 {self.width_px} {self.height_px}" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">',
            f"  <defs>",
            f"    <style>",
            # non-scaling-stroke ensures lines stay thin regardless of zoom/scale
            f"      .cut {{ fill: none; stroke: red; stroke-width: 1px; vector-effect: non-scaling-stroke; }}",
            f"      .score {{ fill: none; stroke: blue; stroke-width: 1px; vector-effect: non-scaling-stroke; }}",
            f"    </style>",
            f"  </defs>",
            f"",
            f"  ",
            f'  <g id="Engrave">',
        ]

        if png_b64:
            svg_lines.append(
                f'    <image width="{self.width_px}" height="{self.height_px}" href="data:image/png;base64,{png_b64}" />'
            )

        svg_lines.append(f"  </g>")

        f"  ",
        svg_lines.append(f'  <g id="Score">')
        for d in detail_paths:
            svg_lines.append(f'    <path class="score" d="{d}" />')
        svg_lines.append(f"  </g>")

        f"  ",
        svg_lines.append(f'  <g id="Cut">')
        for d in cut_paths:
            svg_lines.append(f'    <path class="cut" d="{d}" />')
        svg_lines.append(f"  </g>")

        svg_lines.append(f"</svg>")

        # 4. Save to disk
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            f.write("\n".join(svg_lines))

        print(f"  [Merged] Production file saved to {output_path}")
