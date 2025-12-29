import vtk
import pyvista as pv
import numpy as np
from typing import List, Tuple, Optional
from shapely.geometry import (
    LineString,
    Polygon,
    box,
    MultiPolygon,
    MultiLineString,
    Point,
    MultiPoint,
    GeometryCollection,
)
from shapely.geometry.base import BaseGeometry
from shapely.ops import linemerge, unary_union, nearest_points


class MeshToSvg:
    """
    Converts a 3D mesh into 2D SVGs.
    """

    def __init__(
        self,
        mesh: pv.PolyData,
        canvas_width: int,
        canvas_height: int,
        pixel_per_mm: float,
        parallel_scale: float,
    ):
        self.mesh = mesh
        self.width = canvas_width
        self.height = canvas_height
        self.plotter = pv.Plotter(
            off_screen=True, window_size=[self.width, self.height]
        )
        self.pixel_per_mm = pixel_per_mm
        self.parallel_scale = parallel_scale
        self.bridge_tab_thickness_px = 0.25 * self.pixel_per_mm
        self.alignment_tab_thickness_px = 1.25 * self.pixel_per_mm
        self.tab_overlap_px = 0.25 * self.pixel_per_mm
        self.stroke_width = "0.5"
        self._setup_camera()

    def _setup_camera(self) -> None:
        self.plotter.add_mesh(self.mesh, color="white")
        self.plotter.enable_parallel_projection()
        self.plotter.view_vector([0, -1, 0], viewup=[0, 0, 1])
        self.plotter.reset_camera()
        self.plotter.render()

    def _world_to_pixels(
        self, point_3d: Tuple[float, float, float]
    ) -> Tuple[float, float]:
        renderer = self.plotter.renderer
        renderer.SetWorldPoint(point_3d[0], point_3d[1], point_3d[2], 1.0)
        renderer.WorldToDisplay()
        disp_pt = renderer.GetDisplayPoint()
        return (disp_pt[0], self.height - disp_pt[1])

    # --- GEOMETRY UTILS ---

    def _world_to_pixel(
        self, point_3d: Tuple[float, float, float]
    ) -> Tuple[float, float]:
        """
        Converts a 3D world point to 2D pixel coordinates using the current camera.
        """
        # 1. Get the Coordinate Converter
        coordinate = vtk.vtkCoordinate()
        coordinate.SetCoordinateSystemToWorld()
        coordinate.SetValue(point_3d)

        # 2. Convert to Display (Pixel) coordinates
        # This handles the parallel projection logic internally
        x, y = coordinate.GetComputedDoubleDisplayValue(self.plotter.renderer)

        # 3. Flip Y because VTK (0,0) is bottom-left, SVG (0,0) is top-left
        return (x, self.height - y)

    def _extract_raw_silhouette_lines(self) -> Optional[List[LineString]]:
        # 1. Ensure camera is up-to-date
        self.plotter.render()

        sil_filter = vtk.vtkPolyDataSilhouette()
        sil_filter.SetInputData(self.mesh)
        sil_filter.SetCamera(self.plotter.camera)
        sil_filter.SetEnableFeatureAngle(0)
        sil_filter.Update()

        sil_mesh = pv.wrap(sil_filter.GetOutput())
        if sil_mesh.n_points < 2:
            return None

        lines_2d = []
        lines_array = sil_mesh.lines
        i = 0
        while i < len(lines_array):
            n_points = lines_array[i]
            segment_indices = lines_array[i + 1 : i + 1 + n_points]
            segment_points_3d = sil_mesh.points[segment_indices]

            # Project all points to pixels
            pixel_points = []
            for p in segment_points_3d:
                # We project strictly using the camera logic
                px, py = self._world_to_pixel(p)
                pixel_points.append((px, py))

            if len(pixel_points) >= 2:
                lines_2d.append(LineString(pixel_points))
            i += n_points + 1

        return lines_2d

    def _extract_raw_silhouette_liness(self) -> Optional[List[LineString]]:
        sil_filter = vtk.vtkPolyDataSilhouette()
        sil_filter.SetInputData(self.mesh)
        sil_filter.SetCamera(self.plotter.camera)
        sil_filter.SetEnableFeatureAngle(0)
        sil_filter.Update()
        sil_mesh = pv.wrap(sil_filter.GetOutput())
        if sil_mesh.n_points < 2:
            return None

        lines_2d = []
        lines_array = sil_mesh.lines
        i = 0
        while i < len(lines_array):
            n_points = lines_array[i]
            segment_indices = lines_array[i + 1 : i + 1 + n_points]
            segment_points_3d = sil_mesh.points[segment_indices]
            pixel_points = [self._world_to_pixel(p) for p in segment_points_3d]
            if len(pixel_points) >= 2:
                lines_2d.append(LineString(pixel_points))
            i += n_points + 1
        return lines_2d

    def _trace_mask_to_polygons(self, alpha_mask: np.ndarray) -> List[Polygon]:
        grid_values = np.flipud(alpha_mask).flatten().astype(float)

        grid = pv.ImageData(dimensions=(self.width, self.height, 1))
        grid.point_data["values"] = grid_values

        contours = grid.contour(isosurfaces=[0.5])

        if contours.n_points < 3:
            return []

        lines = contours.lines
        points = contours.points
        points[:, 1] = self.height - points[:, 1]  # Flip Y

        segments = []
        i = 0
        while i < len(lines):
            n = lines[i]
            indices = lines[i + 1 : i + 1 + n]
            pts = points[indices]
            if len(pts) >= 2:
                segments.append(LineString(pts[:, :2]))
            i += n + 1

        merged = linemerge(segments)

        polys = []

        def make_poly(geom):
            if geom.is_closed and len(geom.coords) >= 4:
                return Polygon(geom).buffer(0)
            return None

        if isinstance(merged, LineString):
            p = make_poly(merged)
            if p:
                polys.append(p)
        elif hasattr(merged, "geoms"):
            for geom in merged.geoms:
                p = make_poly(geom)
                if p:
                    polys.append(p)

        return polys

    def _generate_bridges(
        self, polygons: List[Polygon], debug_filename: str
    ) -> BaseGeometry:
        if not polygons:
            return Polygon()

        # --- PHASE 0: TOPOLOGY RECONSTRUCTION ---
        # Critical: Detect if a small polygon is actually a HOLE inside a larger one.
        # If we skip this, the "hole" looks like a piece of debris, and we will accidentally
        # bridge to it, filling it with wood.

        sorted_raw = sorted(polygons, key=lambda p: p.area, reverse=True)
        root_polys = []

        for p in sorted_raw:
            is_hole = False
            for i, root in enumerate(root_polys):
                if root.contains(p):
                    # It's a hole! Subtract it from the root.
                    root_polys[i] = root.difference(p)
                    is_hole = True
                    break

            if not is_hole:
                root_polys.append(p)

        # --- PHASE 1: SORTING ---
        # Sort by area descending. Largest is the anchor. Everything else is an island.
        root_polys.sort(key=lambda p: p.area, reverse=True)

        if not root_polys:
            return Polygon()

        # The largest body is our anchor.
        # We will merge all other bodies (islands) into this one.
        unified_body = root_polys[0]
        islands = root_polys[1:]

        # --- PHASE 2: SEQUENTIAL DRILL & FILL ---
        for island in islands:
            # Calculate Bridge between the growing unified_body and the island
            p_body, p_island = nearest_points(unified_body, island)

            pt1 = np.array([p_body.x, p_body.y])
            pt2 = np.array([p_island.x, p_island.y])
            vec = pt2 - pt1
            dist = np.linalg.norm(vec)

            overlap = 3
            if dist > 0:
                u_vec = vec / dist
                bridge_line = LineString(
                    [pt1 - (u_vec * overlap), pt2 + (u_vec * overlap)]
                )
            else:
                bridge_line = LineString([pt1, pt2])

            bridge_poly = bridge_line.buffer(
                self.bridge_tab_thickness_px / 2.0, cap_style=2
            )

            # Drill (Cut)
            target_drilled = unified_body.difference(bridge_poly)

            # Fill (Merge)
            unified_body = unary_union([target_drilled, bridge_poly, island]).buffer(0)

        # --- PHASE 3: RETURN COLLECTION ---
        return unified_body

    def _get_max_point(
        self, intersection: BaseGeometry, axis_idx: int
    ) -> Optional[Tuple[float, float]]:
        candidates = []
        if intersection.is_empty:
            return None

        # Helper to collect points
        def collect(geom):
            if isinstance(geom, Point):
                candidates.append((geom.x, geom.y))
            elif isinstance(geom, MultiPoint):
                for p in geom.geoms:
                    candidates.append((p.x, p.y))
            elif isinstance(geom, LineString):
                candidates.extend(geom.coords)
            elif isinstance(geom, MultiLineString):
                for line in geom.geoms:
                    candidates.extend(line.coords)
            elif hasattr(geom, "geoms"):  # GeometryCollection
                for g in geom.geoms:
                    collect(g)

        collect(intersection)

        if not candidates:
            return None

        return max(candidates, key=lambda p: p[axis_idx])

    def _validate_tab_connection(
        self, geometry: BaseGeometry, hit_point: Tuple[float, float], mode: str
    ) -> bool:
        w_half = self.alignment_tab_thickness_px / 2.0
        overlap = self.tab_overlap_px

        if mode == "bottom":
            x, y = hit_point
            # Check line segment at y - overlap
            # Note: Y=Height is bottom. Moving UP is decreasing Y.
            y_check = y - overlap
            p1 = Point(x - w_half, y_check)
            p2 = Point(x + w_half, y_check)
            return geometry.contains(p1) and geometry.contains(p2)

        elif mode == "right":
            x, y = hit_point
            # Check line segment at x - overlap
            # Note: X=Width is right. Moving LEFT is decreasing X.
            x_check = x - overlap
            p1 = Point(x_check, y - w_half)
            p2 = Point(x_check, y + w_half)
            return geometry.contains(p1) and geometry.contains(p2)

        return False

    def _find_best_tab_location(
        self, geometry: BaseGeometry, mode: str
    ) -> Optional[Tuple[float, float]]:
        """
        Scans the geometry to find the best location to attach a tab.
        Best location is defined as:
        1. The tab rectangle intersects the geometry cleanly (single component).
        2. It is as close to the edge (bottom or right) as possible.
        """
        if geometry.is_empty:
            return None

        # Scan every 0.5mm
        step = 0.5 * self.pixel_per_mm
        w_half = self.alignment_tab_thickness_px / 2.0

        best_point = None
        best_score = -float(
            "inf"
        )  # We want to maximize the coordinate (closer to edge)

        # Pre-calculate bounds to limit scan
        min_x, min_y, max_x, max_y = geometry.bounds

        if mode == "bottom":
            # Scan X from left to right
            scan_vals = np.arange(min_x + w_half, max_x - w_half, step)
            scan_axis = 0  # X
            ray_axis = 1  # Y
            ray_origin_val = self.height
            ray_target_val = 0
        elif mode == "right":
            # Scan Y from top to bottom
            scan_vals = np.arange(min_y + w_half, max_y - w_half, step)
            scan_axis = 1  # Y
            ray_axis = 0  # X
            ray_origin_val = self.width
            ray_target_val = 0
        else:
            return None

        for val in scan_vals:
            # Construct Ray
            p1 = [0.0, 0.0]
            p2 = [0.0, 0.0]
            p1[scan_axis] = val
            p1[ray_axis] = ray_origin_val
            p2[scan_axis] = val
            p2[ray_axis] = ray_target_val

            ray = LineString([tuple(p1), tuple(p2)])
            intersection = geometry.intersection(ray)

            hit_point = self._get_max_point(intersection, ray_axis)

            if hit_point:
                # Validate connection
                if self._validate_tab_connection(geometry, hit_point, mode):
                    # We want the point closest to the edge (max value on ray_axis)
                    score = hit_point[ray_axis]
                    if score > best_score:
                        best_score = score
                        best_point = hit_point

        return best_point

    def _create_tab_components(
        self, extremity_point: Tuple[float, float], direction: str
    ) -> Tuple[LineString, Polygon]:
        x_edge, y_edge = extremity_point
        w_half = self.alignment_tab_thickness_px / 2.0

        if direction == "bottom":
            y_anchor = y_edge - self.tab_overlap_px
            p1 = (x_edge - w_half, y_anchor)
            p2 = (x_edge - w_half, self.height)
            p3 = (x_edge + w_half, self.height)
            p4 = (x_edge + w_half, y_anchor)
            tab_line = LineString([p1, p2, p3, p4])
            eraser = box(
                x_edge - w_half + 0.1,
                y_anchor - 0.1,
                x_edge + w_half - 0.1,
                y_edge + 5.0,
            )
            return tab_line, eraser
        elif direction == "right":
            x_anchor = x_edge - self.tab_overlap_px
            p1 = (x_anchor, y_edge - w_half)
            p2 = (self.width, y_edge - w_half)
            p3 = (self.width, y_edge + w_half)
            p4 = (x_anchor, y_edge + w_half)
            tab_line = LineString([p1, p2, p3, p4])
            eraser = box(
                x_anchor - 0.1,
                y_edge - w_half + 0.1,
                x_edge + 5.0,
                y_edge + w_half - 0.1,
            )
            return tab_line, eraser
        return None, None

    def _apply_boolean_difference(
        self, base_lines: BaseGeometry, tabs: List[LineString], erasers: List[Polygon]
    ) -> BaseGeometry:
        if erasers:
            total_eraser = unary_union(erasers)
            if not total_eraser.is_valid:
                total_eraser = total_eraser.buffer(0)
            trimmed_lines = base_lines.difference(total_eraser)
        else:
            trimmed_lines = base_lines
        return unary_union([trimmed_lines] + tabs)

    def _flatten_geometry_to_paths(self, geometry: BaseGeometry) -> List[str]:
        paths = []
        if geometry.is_empty:
            return paths
        if isinstance(geometry, LineString):
            coords = list(geometry.coords)
            if len(coords) >= 2:
                d = f"M {coords[0][0]:.2f} {coords[0][1]:.2f} "
                for x, y in coords[1:]:
                    d += f"L {x:.2f} {y:.2f} "
                paths.append(d)
        elif isinstance(geometry, Polygon):
            paths.extend(self._flatten_geometry_to_paths(geometry.exterior))
            for interior in geometry.interiors:
                paths.extend(self._flatten_geometry_to_paths(interior))
        elif hasattr(geometry, "geoms"):
            for part in geometry.geoms:
                paths.extend(self._flatten_geometry_to_paths(part))
        return paths

    def _write_svg(self, geometry: BaseGeometry, filename: str, stroke_color: str):
        path_strings = self._flatten_geometry_to_paths(geometry)
        svg_lines = [
            f'<svg version="1.1" width="{self.width}" height="{self.height}" xmlns="http://www.w3.org/2000/svg">',
            f"",
            # f'<rect width="100%" height="100%" fill="white"/>',
            f"",
        ]
        for d in path_strings:
            svg_lines.append(
                f'<path d="{d}" stroke="{stroke_color}" stroke-width="{self.stroke_width}" fill="none" />'
            )
        svg_lines.append("</svg>")

        import os

        os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, "w") as f:
            f.write("\n".join(svg_lines))

    def save_detail_svg(self, filename: str) -> None:
        raw_lines = self._extract_raw_silhouette_lines()
        if not raw_lines:
            return
        base_geo = linemerge(raw_lines)
        self._write_svg(base_geo, filename, "blue")
        print(f"  [SVG Detail] Saved to {filename}")

    def save_cutout_svg(self, filename: str, alpha_mask: np.ndarray) -> None:
        all_polys = self._trace_mask_to_polygons(alpha_mask)
        if not all_polys:
            print(f"  [SVG Cutout] Warning: Could not trace contour for {filename}")
            return

        valid_polys = [p for p in all_polys if p.area > 20.0]

        # --- PASSING FILENAME FOR DEBUGGING ---
        unified_body = self._generate_bridges(valid_polys, filename)

        outline_lines = unified_body.boundary
        tabs_to_add = []
        erasers_to_subtract = []

        for mode in ["right", "bottom"]:
            pt = self._find_best_tab_location(unified_body, mode)
            if pt:
                t_line, t_eraser = self._create_tab_components(pt, mode)
                tabs_to_add.append(t_line)
                erasers_to_subtract.append(t_eraser)

        final_cut_lines = self._apply_boolean_difference(
            outline_lines, tabs_to_add, erasers_to_subtract
        )

        self._write_svg(final_cut_lines, filename, "red")
        print(f"  [SVG Cutout] Saved to {filename}")

    def close(self) -> None:
        self.plotter.close()
