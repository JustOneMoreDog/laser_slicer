"""Frame configuration for alignment frames.

This module provides FrameConfig (pre-calculated pixel values) and
FrameConfigBuilder (converts SlicerSettings to FrameConfig).

This decouples frame creation from SlicerSettings and eliminates
repeated mm-to-pixel conversions throughout the frame code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from relief_slicer.config import SlicerSettings


@dataclass(frozen=True)
class FrameConfig:
    """Pre-calculated frame configuration in pixels.
    
    All values are in pixels, ready for direct use in geometry operations.
    This is immutable (frozen) to prevent accidental modification.
    
    Attributes:
        frame_thickness_px: Thickness of the L-frame's structural parts.
        hairline_width_px: Width of hairline cuts (non-structural).
        peg_hole_size_px: Size of square alignment peg holes (includes kerf).
        static_padding_px: Padding between content and frame inner edge.
        svg_edge_inset_px: Inset from SVG canvas edges.
        kerf_px: Kerf compensation in pixels.
        bridge_thickness_px: Width of bridges to slice content.
        bridge_overlap_px: Extension of bridges past geometry edges.
        peg_position_ratio: Position ratio for vertical peg holes (0.0-1.0).
        bridge_position_ratios: Position ratios for bridges on structural edges.
        slice_number_padding_ratio: Padding around slice number text.
        slice_number_size_ratio: Size of slice number relative to frame thickness.
    """
    
    # Core frame dimensions
    frame_thickness_px: float
    hairline_width_px: float
    peg_hole_size_px: float
    
    # Padding values
    static_padding_px: float
    svg_edge_inset_px: float
    kerf_px: float
    
    # Bridge configuration
    bridge_thickness_px: float
    bridge_overlap_px: float
    
    # Position ratios (kept as ratios, applied during bounds calculation)
    peg_position_ratio: float
    bridge_position_ratios: tuple[float, float]
    
    # Slice number styling
    slice_number_padding_ratio: float
    slice_number_size_ratio: float


class FrameConfigBuilder:
    """Builds FrameConfig from SlicerSettings with pixel conversion.
    
    This centralizes all mm-to-pixel conversions in one place and
    ensures consistent calculations throughout the frame code.
    
    Example:
        >>> builder = FrameConfigBuilder(settings, pixel_per_mm=20.0)
        >>> config = builder.build()
        >>> print(config.frame_thickness_px)  # Already in pixels
    """
    
    def __init__(self, settings: SlicerSettings, pixel_per_mm: float) -> None:
        """Initialize the builder.
        
        Args:
            settings: SlicerSettings with mm values.
            pixel_per_mm: Conversion ratio from millimeters to pixels.
        """
        self._settings = settings
        self._px_per_mm = pixel_per_mm
    
    def build(self) -> FrameConfig:
        """Build a FrameConfig with all values pre-calculated in pixels.
        
        Returns:
            FrameConfig with pixel values ready for geometry operations.
        """
        s = self._settings
        px = self._px_per_mm
        
        return FrameConfig(
            frame_thickness_px=s.border_frame_thickness_mm * px,
            hairline_width_px=s.hairline_width_px,
            peg_hole_size_px=(s.peg_hole_size_mm * px) + (s.kerf_mm * px),
            static_padding_px=s.static_padding_mm * px,
            svg_edge_inset_px=s.svg_edge_inset_px,
            kerf_px=s.kerf_mm * px,
            bridge_thickness_px=s.bridge_thickness_mm * px,
            bridge_overlap_px=s.bridge_overlap_px,
            peg_position_ratio=s.peg_position_ratio,
            bridge_position_ratios=s.bridge_position_ratios,
            slice_number_padding_ratio=s.slice_number_padding_ratio,
            slice_number_size_ratio=s.slice_number_size_ratio,
        )
