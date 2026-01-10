"""
Slice packer using 2D bin packing algorithm.

This module uses the rectpack library to efficiently pack slices
into material sheets, minimizing the number of sheets needed.
"""

from __future__ import annotations

import math
from pathlib import Path

import rectpack

from relief_slicer.logging_config import get_logger
from relief_slicer.packer.sheet_builder import save_sheet_svg
from relief_slicer.packer.types import FramedSlice, PackedSheet, PackedSlice

logger = get_logger(__name__)


class SlicePacker:
    """
    Packs slices into material sheets using 2D bin packing.

    Uses the rectpack library with rotation disabled to arrange
    slices efficiently across material sheets.

    Example:
        >>> packer = SlicePacker(
        ...     material_width_mm=290.0,
        ...     material_height_mm=1200.0,
        ...     padding_mm=1.0,
        ... )
        >>> packer.pack(slice_data_list)
        >>> packer.save(output_dir, "model_name", canvas_width, canvas_height)
    """

    def __init__(
        self,
        material_width_mm: float,
        material_height_mm: float,
        padding_mm: float = 1.0,
        max_bins: int = 10000,
        bin_warning_threshold: int = 10,
    ) -> None:
        """
        Initialize the slice packer.

        Args:
            material_width_mm: Width of material sheets in millimeters.
            material_height_mm: Height of material sheets in millimeters.
            padding_mm: Padding between slices and from material edges in millimeters.
            max_bins: Maximum number of material sheets to create.
            bin_warning_threshold: Warn user if more than this many sheets are needed.
        """
        self._material_width = material_width_mm
        self._material_height = material_height_mm
        self._padding = padding_mm
        self._max_bins = max_bins
        self._bin_warning_threshold = bin_warning_threshold
        self._sheets: list[PackedSheet] = []

    @property
    def sheets(self) -> list[PackedSheet]:
        """Get the packed sheets after calling pack()."""
        return self._sheets

    @property
    def num_sheets(self) -> int:
        """Get the number of sheets after packing."""
        return len(self._sheets)

    def pack(self, slices: list[FramedSlice]) -> None:
        """
        Pack slices into material sheets.

        Uses rectpack with rotation disabled. Each slice is placed
        with padding around it to prevent overlap. Padding is also
        applied at material edges.

        Args:
            slices: List of FramedSlice objects to pack.

        Raises:
            ValueError: If slices cannot fit in the available bins.
            KeyboardInterrupt: If user aborts due to high sheet count.
        """
        if not slices:
            self._sheets = []
            return

        # Create packer with rotation disabled
        packer = rectpack.newPacker(rotation=False)

        # Effective bin size accounts for edge padding on all sides
        effective_width = int(self._material_width - 2 * self._padding)
        effective_height = int(self._material_height - 2 * self._padding)

        # Add bins (material sheets) - create max_bins available
        for _ in range(self._max_bins):
            packer.add_bin(effective_width, effective_height)

        # Add rectangles (slices) with padding between them
        # Use the framed dimensions (includes border frame)
        # Use ceil to avoid truncation causing overlaps
        for idx, slice_data in enumerate(slices):
            rect_width = math.ceil(slice_data.framed_width_mm + self._padding)
            rect_height = math.ceil(slice_data.framed_height_mm + self._padding)
            packer.add_rect(rect_width, rect_height, rid=idx)

        # Run the packing algorithm
        packer.pack()

        # Check if all rectangles were packed
        all_rects = packer.rect_list()
        if len(all_rects) != len(slices):
            unpacked_count = len(slices) - len(all_rects)
            raise ValueError(
                f"Could not pack all slices. {unpacked_count} slices did not fit "
                f"in {self._max_bins} sheets of {self._material_width}mm x {self._material_height}mm material."
            )

        # Organize results by bin, offsetting coordinates by edge padding
        bins_dict: dict[int, list[tuple[int, float, float, FramedSlice]]] = {}

        for bin_idx, x, y, width, height, rid in all_rects:
            if bin_idx not in bins_dict:
                bins_dict[bin_idx] = []
            # Offset by edge padding so slices aren't at material edge
            offset_x = float(x) + self._padding
            offset_y = float(y) + self._padding
            bins_dict[bin_idx].append((rid, offset_x, offset_y, slices[rid]))

        # Build PackedSheet objects
        self._sheets = []
        for bin_idx in sorted(bins_dict.keys()):
            packed_slices = [
                PackedSlice(
                    slice_data=slice_data,
                    x_mm=x,
                    y_mm=y,
                )
                for rid, x, y, slice_data in bins_dict[bin_idx]
            ]
            self._sheets.append(PackedSheet(bin_index=bin_idx, slices=packed_slices))

        logger.info("Packed %d slices into %d sheets", len(slices), self.num_sheets)

        # Check for high bin count and warn
        if self.num_sheets >= self._bin_warning_threshold:
            logger.warning(
                "\nWARNING: This model will require %d pieces of material.\n"
                "Ideally you would want it to be closer to 5.\n"
                "Increasing the slice thickness and/or decreasing model size "
                "will both help reduce the material usage.\n"
                "I suggest you start with increasing slice thickness. "
                "You can use --debug to see what these thicker slices will look like.",
                self.num_sheets,
            )
            response = input("Do you want to continue? [y/N]: ")
            if response.lower() != "y":
                raise KeyboardInterrupt("Aborted by user.")

    def save(
        self,
        output_dir: Path,
        model_name: str,
        canvas_width_px: int,
        canvas_height_px: int,
        merged_slices_dir: Path | None = None,
    ) -> None:
        """
        Save all packed sheets as SVG files.

        Args:
            output_dir: Directory to save the SVG files.
            model_name: Base name for the output files.
            canvas_width_px: Original canvas width in pixels.
            canvas_height_px: Original canvas height in pixels.
            merged_slices_dir: If provided, save merged slice SVGs to this directory.
        """
        logger.info("\n--- Generating Sheet SVGs ---")

        for sheet in self._sheets:
            output_path = output_dir / f"{model_name}_{sheet.bin_index:03d}.svg"
            save_sheet_svg(
                sheet=sheet,
                output_path=output_path,
                material_width_mm=self._material_width,
                material_height_mm=self._material_height,
                canvas_width_px=canvas_width_px,
                canvas_height_px=canvas_height_px,
                padding_mm=self._padding,
                merged_slices_dir=merged_slices_dir,
            )

        if merged_slices_dir is not None:
            logger.debug("  Merged slices saved to %s", merged_slices_dir)
        logger.info("\nOutput: %s", output_dir)
