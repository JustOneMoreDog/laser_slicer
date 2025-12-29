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

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `--input-stl` | *(required)* | Path to the input STL file |
| `--slice-thickness` | `2.5` | Thickness of each slice in mm |
| `--output-dir` | `output_slices/{model}` | Output directory |
| `--resolution` | `2048` | Canvas resolution in pixels |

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