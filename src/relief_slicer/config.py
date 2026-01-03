"""
Configuration management for relief_slicer.

This module provides Pydantic-based configuration loading from YAML files,
supporting both laser profiles and per-model overrides.

Configuration Hierarchy (later overrides earlier):
1. Built-in defaults (in this file)
2. Laser profile (lasers/{laser_type}.yaml)
3. Model override (models/{model_name}.yaml)
4. CLI arguments (highest priority)

Example Usage:
    settings, messages = SlicerSettings.load(laser_type="co2_55w")
    print(settings.kerf_mm)  # Direct access, no nesting
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class SlicerSettings(BaseModel):
    """
    Complete slicer configuration.

    All settings are at the top level (no nesting) for simplicity.
    Can be loaded from YAML files with a cascading override system.
    """

    # === Input/Output Settings ===

    input_stl: Path | None = Field(
        default=None,
        description="Path to the input STL file.",
    )

    output_dir: Path | None = Field(
        default=None,
        description="Output directory. Defaults to output_slices/{model_name}.",
    )

    debug: bool = Field(
        default=False,
        description="Output intermediate files (PNGs, individual SVGs) for debugging.",
    )

    # === Material Settings ===

    material_width_mm: float = Field(
        default=300.0,
        ge=10.0,
        description="Width of the material sheet in millimeters.",
    )

    material_height_mm: float = Field(
        default=300.0,
        ge=10.0,
        description="Height of the material sheet in millimeters.",
    )

    # === Slicing Settings ===

    slice_thickness_mm: float = Field(
        default=4.0,
        ge=0.5,
        description="Thickness of each slice in millimeters.",
    )

    slicing_strategy: str = Field(
        default="split-half",
        description="Slicing strategy: 'split-half' or 'right-to-left'.",
    )

    # === Rendering Settings ===

    render_resolution: int = Field(
        default=2048,
        ge=256,
        description="Canvas resolution in pixels (used for width and height).",
    )

    camera_margin: float = Field(
        default=1.25,
        ge=1.0,
        description=(
            "Margin multiplier for camera viewport. 1.25 = 25% extra space "
            "around the model to accommodate the border frame and padding."
        ),
    )

    # === SVG/Laser Settings ===

    kerf_mm: float = Field(
        default=0.30,
        ge=0,
        description=(
            "Laser beam width in mm. Cut paths are expanded by kerf/2 "
            "to compensate for material removed by the laser."
        ),
    )

    bridge_thickness_mm: float = Field(
        default=1.25,
        ge=0.1,
        description="Width of bridges connecting disconnected islands to the frame.",
    )

    border_frame_thickness_mm: float = Field(
        default=6.0,
        ge=1.0,
        description="Width of the U-shaped border frame for alignment.",
    )

    static_padding_mm: float = Field(
        default=3.0,
        ge=0,
        description="Extra padding around content within the frame.",
    )

    slice_padding_mm: float = Field(
        default=1.0,
        ge=0,
        description="Padding between slices when packing into material sheets.",
    )

    peg_hole_size_mm: float = Field(
        default=3.0,
        ge=0,
        description="Size of square alignment peg holes in bottom corners. 0 to disable.",
    )

    svg_edge_inset_px: float = Field(
        default=5.0,
        ge=1,
        description="Pixels to inset the frame from the SVG canvas edges.",
    )

    min_polygon_area_px: float = Field(
        default=100.0,
        ge=0,
        description="Minimum polygon area in pixels² to keep (filters noise).",
    )

    bridge_overlap_px: float = Field(
        default=5.0,
        ge=0,
        description="How far bridge endpoints extend past geometry edges.",
    )

    stroke_width: str = Field(
        default="0.5",
        description="SVG stroke width for paths (as string for SVG compatibility).",
    )

    class Config:
        """Pydantic config."""

        extra = "ignore"  # Ignore unknown fields in YAML

    @property
    def resolved_output_dir(self) -> Path:
        """Get the output directory, defaulting to output_slices/{model_name}."""
        if self.output_dir is not None:
            return self.output_dir
        if self.input_stl is not None:
            return Path("output_slices") / self.input_stl.stem
        return Path("output_slices") / "unnamed"

    @classmethod
    def load(
        cls,
        laser_type: str = "co2_55w",
        model_name: str | None = None,
    ) -> tuple["SlicerSettings", list[str]]:
        """
        Load settings with cascading overrides.

        Args:
            laser_type: Name of laser profile (without .yaml extension).
            model_name: Optional model name for per-model overrides.

        Returns:
            Tuple of (SlicerSettings, list of info messages about loaded configs).
        """
        messages: list[str] = []
        config_data: dict[str, Any] = {}

        # 1. Load laser profile
        laser_path = LASERS_DIR / f"{laser_type}.yaml"
        if laser_path.exists():
            with open(laser_path) as f:
                laser_data = yaml.safe_load(f) or {}
            config_data = _deep_merge(config_data, laser_data)
            messages.append(f"Loaded laser profile: {laser_path.name}")
        else:
            available = list_available_lasers()
            if available:
                messages.append(
                    f"Warning: Laser profile '{laser_type}' not found. "
                    f"Available: {', '.join(available)}"
                )
            else:
                messages.append(f"Warning: No laser profiles found in {LASERS_DIR}")

        # 2. Load model override if provided
        if model_name:
            model_path = MODELS_DIR / f"{model_name}.yaml"
            if model_path.exists():
                with open(model_path) as f:
                    model_data = yaml.safe_load(f) or {}
                config_data = _deep_merge(config_data, model_data)
                messages.append(f"Loaded model override: {model_path.name}")

        # 3. Create settings from merged data
        settings = cls.model_validate(config_data)

        return settings, messages

    def to_yaml(self, path: Path) -> None:
        """
        Export current settings as YAML template.

        Useful for creating new laser profiles or model overrides.
        """
        with open(path, "w") as f:
            yaml.dump(
                self.model_dump(exclude_none=True),
                f,
                default_flow_style=False,
                sort_keys=False,
            )


# =============================================================================
# Helper Functions
# =============================================================================


def _get_project_root() -> Path:
    """Get the project root directory (where pyproject.toml lives)."""
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    # Fallback to cwd if not found
    return Path.cwd()


PROJECT_ROOT = _get_project_root()
LASERS_DIR = PROJECT_ROOT / "lasers"
MODELS_DIR = PROJECT_ROOT / "models"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """
    Deep merge two dictionaries, with override taking precedence.

    Args:
        base: Base dictionary.
        override: Dictionary with values to override.

    Returns:
        New dictionary with merged values.
    """
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def list_available_lasers() -> list[str]:
    """List available laser profiles."""
    if not LASERS_DIR.exists():
        return []
    return sorted(p.stem for p in LASERS_DIR.glob("*.yaml"))


def list_available_models() -> list[str]:
    """List available model overrides."""
    if not MODELS_DIR.exists():
        return []
    return sorted(p.stem for p in MODELS_DIR.glob("*.yaml") if p.name != ".keep")


# =============================================================================
# Backwards Compatibility
# =============================================================================

# Alias for code that still imports SvgSettings
# TODO: Remove after all code is updated
SvgSettings = SlicerSettings
