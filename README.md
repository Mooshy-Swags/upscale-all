# upscale-all

Batch image upscaler wrapping [Real-ESRGAN ncnn-vulkan](https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan).

Walks all images under an input directory (recursively, preserving relative
paths) and writes results to an output directory:

- If **width < minimum width OR height < minimum height**, the smallest factor
  in `1.5x, 2.0x, 2.5x, 3.0x, 3.5x, 4.0x` that brings **both** dimensions up to
  the minimum resolution is chosen (capped at 4.0x), then the image is upscaled
  by Real-ESRGAN's native integer scale (2x, 3x, or 4x) preserving its aspect
  ratio exactly.
- Otherwise the image is copied to the output directory unchanged.
- If output and input directories are the same, outputs are named
  `upscaled_<original>` and files already starting with `upscaled_` are skipped.
- If the output directory is not empty, you are warned and asked to confirm
  before anything is written.

## Requirements

- Python 3.10+ with Pillow (`pip install Pillow`)
- `realesrgan-ncnn-vulkan` binary on `PATH`, or pass `--realesrgan /path/to/binary`
  (or set `REALESRGAN_BIN`), along with its model files.

## Usage

```bash
./upscale_all.py INPUT_DIR OUTPUT_DIR [options]
```

### Options

| Flag | Description |
| --- | --- |
| `-r, --min-resolution RES` | Minimum resolution (default `4k`). Presets: `480p`, `720p`/`hd`, `1080p`/`fhd`, `1440p`/`2k`/`qhd`, `4k`/`uhd`, `5k`, `8k`. Or explicit `WIDTHxHEIGHT` / `WIDTH,HEIGHT`, e.g. `3840x2160` or `2560,1440`. |
| `--realesrgan PATH` | Path to the Real-ESRGAN ncnn-vulkan binary. |
| `-n, --model NAME` | Model name (passed as `-n`), e.g. `realesrgan-x4plus-anime` (4x-only) or `realesr-animevideov3` (default; 2x/3x/4x). |
| `--model-dir DIR` | Model directory (passed as `-m`). |
| `-t, --tile-size N` | Tile size (passed as `-t`). |
| `-g, --gpu-id N` | GPU id (passed as `-g`). |
| `-x, --tta` | Enable TTA mode (passed as `-x`). |
| `--no-recursive` | Only process images directly in `INPUT_DIR`. |
| `-y, --yes` | Proceed without prompting when the output directory is non-empty. |
| `--dry-run` | Print the planned decisions without writing anything. |

### Examples

```bash
# Default 4k target, recursive
./upscale_all.py ~/Pictures/wallpapers ~/Pictures/upscaled

# Upscale everything below 1080p
./upscale_all.py ./in ./out -r 1080p

# Custom minimum resolution
./upscale_all.py ./in ./out -r 2560,1440

# In-place: writes upscaled_* files next to originals
./upscale_all.py ./pics ./pics

# Preview decisions
./upscale_all.py ./in ./out --dry-run
```

## Notes

- Real-ESRGAN ncnn-vulkan only supports integer scale factors (`-s 2|3|4`).
  The tool runs Real-ESRGAN at the smallest scale the model supports that is
  ≥ the chosen factor and keeps its native output untouched — no post-resize
  reshaping. Both dimensions are multiplied by the same integer, so the
  original aspect ratio is preserved exactly. (A 1.5x requirement therefore
  produces 2x output.)
- **Model scales**: `realesr-animevideov3` (the default) has native x2/x3/x4
  models, so 2x/3x/4x are all valid. `realesrgan-x4plus`,
  `realesrgan-x4plus-anime`, and `realesrnet-x4plus` are **4x-only** — this
  ncnn-vulkan build produces a broken tiled image if you pass `-s 2` or `-s 3`
  to them, so the tool always runs those models at 4x (output will be 4x the
  original dimensions).
- Output images keep the input format (PNG, JPEG, WebP, BMP). JPEG/WebP
  outputs are saved at quality 95; EXIF orientation is preserved for JPEG/WebP.
- Alpha channels depend on your Real-ESRGAN build (upstream
  ncnn-vulkan builds typically ignore alpha).
- Failed files are reported and skipped; the run continues and exits non-zero
  if any file failed.
