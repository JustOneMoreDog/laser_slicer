import os
import shutil
import numpy as np
from ArtifactMerger import ArtifactMerger
from MeshSlicer import MeshSlicer
from MeshToDepthMap import MeshToDepthMap
from MeshToSvg import MeshToSvg

# --- Configuration ---
STL_FILE = "terminator.stl"
SLICE_THICKNESS_MM = 2.5
OUTPUT_DIR = f"output_slices/{STL_FILE.split('.')[0]}"
RESOLUTION = [2048, 2048]


def setup_directories(directory: str):
    if os.path.exists(directory):
        shutil.rmtree(directory)
    os.makedirs(f"{directory}/png", exist_ok=True)
    os.makedirs(f"{directory}/svg_detail", exist_ok=True)
    os.makedirs(f"{directory}/svg_cutout", exist_ok=True)
    os.makedirs(f"{directory}/merged_slices", exist_ok=True)
    print(f"Initialized output directory: {directory}")


def main():
    print("--- Starting Slicing ---")
    setup_directories(OUTPUT_DIR)

    slicer = MeshSlicer()

    try:
        slicer.load_mesh(STL_FILE)
        slicer.orient_mesh()

        _, _, total_depth = slicer.get_slicing_bounds()
        est_slices = int(np.ceil(total_depth / SLICE_THICKNESS_MM))
        print(f"Model Depth: {total_depth:.2f}mm. Estimated Slices: {est_slices}")

        cam_settings = slicer.get_global_camera_settings(RESOLUTION[0], RESOLUTION[1])
        print(
            f"Global Scale: {cam_settings['width_mm']:.2f}mm x {cam_settings['height_mm']:.2f}mm"
        )
        merger = ArtifactMerger(
            width_mm=cam_settings["width_mm"],
            height_mm=cam_settings["height_mm"],
            width_px=RESOLUTION[0],
            height_px=RESOLUTION[1],
        )
        pixel_per_mm = RESOLUTION[0] / cam_settings["width_mm"]
        print(f"Physical Scale: {pixel_per_mm:.2f} pixels per mm")

        for slice_idx, slice_mesh in slicer.yield_slices(SLICE_THICKNESS_MM):
            print(f"Processing Slice {slice_idx}...")

            alpha_mask = None  # Hold in memory

            # --- Generate Depth Map ---
            depth_converter = MeshToDepthMap(
                mesh=slice_mesh,
                canvas_width=RESOLUTION[0],
                canvas_height=RESOLUTION[1],
            )
            try:
                png_path = f"{OUTPUT_DIR}/png/engrave_{slice_idx:03d}.png"
                depth_converter.save(png_path)

                # Get the boolean mask for the SVG cutout
                alpha_mask = depth_converter.get_alpha_mask()
            finally:
                depth_converter.close()

            # --- Generate SVGs ---
            svg_converter = MeshToSvg(
                mesh=slice_mesh,
                canvas_width=RESOLUTION[0],
                canvas_height=RESOLUTION[1],
                pixel_per_mm=pixel_per_mm,
                parallel_scale=cam_settings["parallel_scale"],
            )
            try:
                detail_path = f"{OUTPUT_DIR}/svg_detail/score_{slice_idx:03d}.svg"
                svg_converter.save_detail_svg(detail_path)

                if alpha_mask is not None:
                    cutout_path = f"{OUTPUT_DIR}/svg_cutout/cut_{slice_idx:03d}.svg"
                    svg_converter.save_cutout_svg(cutout_path, alpha_mask)
            finally:
                svg_converter.close()

            # --- Merge Artifacts ---
            merger.merge(
                png_path,
                cutout_path,
                detail_path,
                f"{OUTPUT_DIR}/merged_slices/slice_{slice_idx:03d}.svg",
            )

    except Exception as e:
        print(f"CRITICAL ERROR: {e}")
        import traceback

        traceback.print_exc()

    print("--- Slicing Complete ---")


if __name__ == "__main__":
    main()
