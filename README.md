# Relief Slicer

Slicing 3D models into thin layers that are then laser engraved with depth-like shading to create detailed physical relief sculptures.

## Installation

```bash
pip install -e .
```

## Usage

```bash
relief-slicer --input-stl path/to/model.stl
```

Note: The code assumes your model is correctly oriented and facing forward.

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `--input-stl` | *(required)* | Path to the input STL file |
| `--slice-thickness` | `4` | Thickness of each slice in mm |
| `--output-dir` | `output_slices/{model}` | Output directory |
| `--resolution` | `2048` | Canvas resolution in pixels |
| `--material-width` | `300` | Material sheet width in mm |
| `--material-height` | `300` | Material sheet height in mm |
| `--laser-type` | `co2_55w` | Laser profile to use (see below) |

## Configuration

Relief Slicer uses a hierarchical YAML configuration system:

```
Built-in defaults → Laser profile → Model override → CLI args
```

### Laser Profiles (`lasers/`)

Laser profiles define settings specific to your laser cutter. The default profile `co2_55w.yaml` is configured for a 55W CO2 laser.

**Creating a new laser profile:**

```bash
# Copy the default profile
cp lasers/co2_55w.yaml lasers/my_laser.yaml

# Edit the settings
nano lasers/my_laser.yaml

# Use your profile
relief-slicer --input-stl model.stl --laser-type my_laser
```

**Key laser settings:**

| Setting | Default | Description |
|---------|---------|-------------|
| `svg.kerf_mm` | `0.30` | Laser beam width. Cut paths expand by kerf/2 |
| `svg.bridge_thickness_mm` | `1.25` | Width of support bridges |
| `svg.min_polygon_area_px` | `100` | Filter small noise polygons |

### Model Overrides (`models/`)

Override settings for specific models by creating a YAML file matching the STL filename.

**Example:** For `dragon.stl`, create `models/dragon.yaml`:

```yaml
# dragon.yaml - Custom settings for the dragon model
svg:
  kerf_mm: 0.25          # Tighter tolerances for this model
  min_polygon_area_px: 50  # Keep more fine detail

slice_thickness_mm: 3.0    # Thinner slices for more detail
```

When you run `relief-slicer --input-stl dragon.stl`, it will:
1. Load the laser profile (default: `co2_55w`)
2. Detect and load `models/dragon.yaml` (if it exists)
3. Print `[Config] Loaded model override: dragon.yaml`

> **Note:** The `models/` directory is gitignored since model configs are user-specific.

## Output

Files are generated in `output_slices/{model_name}/merged_slices/`:

```
merged_slices/
├── slice_000.svg
├── slice_001.svg
├── slice_002.svg
└── ...
```

Each SVG contains three layers:
- **Grayscale depth map** — for engraving shading
- **Score lines** — for surface detail
- **Cut path** — for cutting out the slice shape

## Lightburn Workflow

1. Open `merged_slices/slice_XXX.svg` in Lightburn
2. Configure each layer:

| Layer | Type | Speed | Power | Notes |
|-------|------|-------|-------|-------|
| Grayscale | Image | TBD | TBD | *Placeholder for xTool P2S 55W settings* |
| Score | Line | TBD | TBD | *Placeholder* |
| Cut | Line | TBD | TBD | *Placeholder* |

3. Repeat for each slice
4. Stack and glue the finished pieces

## License

This work is licensed under a [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-nc-sa/4.0/).