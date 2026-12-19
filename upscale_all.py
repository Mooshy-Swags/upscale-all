#!/usr/bin/env python3
"""Batch upscale images with Real-ESRGAN (ncnn-vulkan).

Walks every image under INPUT_DIR and writes results to OUTPUT_DIR, preserving
the relative directory structure. Images whose width and height are both at
least the minimum resolution are copied unchanged. Any other image is upscaled
by the smallest factor in {1.5, 2.0, 2.5, 3.0, 3.5, 4.0} that brings both
dimensions up to the minimum resolution (capped at 4.0x).

Real-ESRGAN ncnn-vulkan only accepts integer scale factors (2, 3, 4), so the
tool runs it at the smallest integer scale >= the chosen factor and keeps
Real-ESRGAN's native output untouched. Both dimensions are multiplied by the
same integer, so the original aspect ratio is preserved exactly.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    sys.exit(
        "error: Pillow is required (install with: pip install Pillow)"
    )

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
PREFIX = "upscaled_"

# Native scale factors each Real-ESRGAN ncnn-vulkan model supports without
# corrupting the output. realesr-animevideov3 ships separate x2/x3/x4 models;
# the x4plus/realesrnet models are 4x-only (using -s 2/3 on them produces a
# broken tiled image).
DEFAULT_MODEL = "realesr-animevideov3"
MODEL_SCALES = {
    "realesr-animevideov3": (2, 3, 4),
    "realesrgan-x4plus": (4,),
    "realesrgan-x4plus-anime": (4,),
    "realesrnet-x4plus": (4,),
}

# (numerator, factor) with factor = numerator / 2
FACTORS = [(3, 1.5), (4, 2.0), (5, 2.5), (6, 3.0), (7, 3.5), (8, 4.0)]

RESOLUTION_PRESETS = {
    "480p": (854, 480),
    "720p": (1280, 720),
    "hd": (1280, 720),
    "1080p": (1920, 1080),
    "fhd": (1920, 1080),
    "1440p": (2560, 1440),
    "qhd": (2560, 1440),
    "2k": (2560, 1440),
    "4k": (3840, 2160),
    "uhd": (3840, 2160),
    "5k": (5120, 2880),
    "8k": (7680, 4320),
}


def parse_resolution(value: str) -> tuple[int, int]:
    """Parse a preset name (4k, 1080p, 2k, ...) or WIDTHxHEIGHT / WIDTH,HEIGHT."""
    key = value.strip().lower()
    if key in RESOLUTION_PRESETS:
        return RESOLUTION_PRESETS[key]

    for sep in ("x", "X", ",", "×"):
        if sep in value:
            parts = value.split(sep)
            if len(parts) == 2:
                try:
                    w, h = int(parts[0].strip()), int(parts[1].strip())
                except ValueError:
                    break
                if w > 0 and h > 0:
                    return (w, h)
                break

    presets = ", ".join(sorted(RESOLUTION_PRESETS))
    raise argparse.ArgumentTypeError(
        f"invalid resolution {value!r}: use a preset ({presets}) "
        "or WIDTHxHEIGHT (e.g. 3840x2160 or 3840,2160)"
    )


def choose_factor(width: int, height: int, target: tuple[int, int], model: str | None):
    """Return (factor, model_scale, model_scales) or None if no upscale needed.

    Upscale is needed when either dimension is below the target resolution.
    The chosen factor is the smallest in FACTORS such that both scaled
    dimensions reach the target; if even 4.0x is insufficient, 4.0x is used.
    Real-ESRGAN only supports integer scales, so model_scale is the smallest
    scale supported by the model that is >= factor. x4-only models always run
    at their native 4x.
    """
    target_w, target_h = target
    if width >= target_w and height >= target_h:
        return None

    chosen_num = 8  # 4.0x cap
    for num, _factor in FACTORS:
        if width * num >= 2 * target_w and height * num >= 2 * target_h:
            chosen_num = num
            break

    factor = chosen_num / 2
    allowed = MODEL_SCALES.get(model or DEFAULT_MODEL, (4,))
    valid = [s for s in allowed if s >= factor]
    model_scale = min(valid) if valid else max(allowed)
    return factor, model_scale, allowed


def resolve_binary(value: str | None) -> str:
    candidate = value or os.environ.get("REALESRGAN_BIN") or "realesrgan-ncnn-vulkan"
    if os.sep in candidate:
        path = Path(candidate).expanduser()
        if not path.is_file() or not os.access(path, os.X_OK):
            raise SystemExit(f"error: Real-ESRGAN binary is not executable: {path}")
        return str(path)
    found = shutil.which(candidate)
    if not found:
        raise SystemExit(
            f"error: could not find {candidate!r} on PATH. "
            "Install Real-ESRGAN ncnn-vulkan or pass --realesrgan /path/to/binary."
        )
    return found


def collect_images(
    input_dir: Path, output_dir: Path, recursive: bool, in_place: bool
) -> list[Path]:
    """Return image paths under input_dir as a snapshot (sorted)."""
    output_resolved = output_dir.resolve()

    images: list[Path] = []
    if recursive:
        walker = os.walk(input_dir, followlinks=False)
    else:
        try:
            entries = sorted(os.scandir(input_dir), key=lambda e: e.name)
        except OSError as exc:
            raise SystemExit(f"error: cannot read {input_dir}: {exc}")
        walker = [
            (
                str(input_dir),
                [],
                [e.name for e in entries if e.is_file(follow_symlinks=False)],
            )
        ]

    for root, dirs, files in walker:
        root_path = Path(root)
        # Never descend into the output directory if it lives inside input.
        dirs[:] = sorted(
            d for d in dirs if (root_path / d).resolve() != output_resolved
        )
        for name in sorted(files):
            if Path(name).suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if in_place and name.startswith(PREFIX):
                continue
            images.append(root_path / name)

    return images


def run_realesrgan(
    binary: str,
    src: Path,
    tmp_png: Path,
    scale: int,
    args: argparse.Namespace,
) -> None:
    cmd = [binary, "-i", str(src), "-o", str(tmp_png), "-s", str(scale)]
    if args.model:
        cmd += ["-n", args.model]
    if args.model_dir:
        cmd += ["-m", str(args.model_dir)]
    if args.tile_size is not None:
        cmd += ["-t", str(args.tile_size)]
    if args.gpu_id is not None:
        cmd += ["-g", str(args.gpu_id)]
    if args.tta:
        cmd.append("-x")

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        detail = (proc.stdout or "").strip()
        if len(detail) > 1500:
            detail = "..." + detail[-1500:]
        raise RuntimeError(
            f"Real-ESRGAN exited with status {proc.returncode}"
            + (f": {detail}" if detail else "")
        )
    if not tmp_png.is_file() or tmp_png.stat().st_size == 0:
        raise RuntimeError("Real-ESRGAN did not produce an output image")


def save_image(
    img: Image.Image,
    out_path: Path,
    fmt: str | None,
    exif: bytes | None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs: dict = {}
    if fmt in ("JPEG", "BMP") and img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    if fmt == "JPEG":
        save_kwargs["quality"] = 95
    elif fmt == "WEBP":
        save_kwargs["quality"] = 95
    if exif and fmt in ("JPEG", "WEBP"):
        save_kwargs["exif"] = exif
    if fmt:
        img.save(out_path, format=fmt, **save_kwargs)
    else:
        img.save(out_path, **save_kwargs)


def process_one(
    src: Path,
    rel: Path,
    output_dir: Path,
    target: tuple[int, int],
    in_place: bool,
    binary: str,
    args: argparse.Namespace,
    tmp_dir: Path,
    index: int,
) -> tuple[str, str]:
    """Process a single image. Returns (action, detail)."""
    try:
        with Image.open(src) as im:
            width, height = im.size
            fmt = im.format
            exif = im.info.get("exif")
    except Exception as exc:  # noqa: BLE001 - report and continue
        raise RuntimeError(f"cannot read image: {exc}") from exc

    rel_out = rel.parent / (PREFIX + rel.name) if in_place else rel
    out_path = output_dir / rel_out

    decision = choose_factor(width, height, target, args.model)
    if decision is None:
        if not args.dry_run:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out_path)
        return "copied", f"{width}x{height} already >= {target[0]}x{target[1]}"

    factor, model_scale, allowed = decision
    out_w, out_h = width * model_scale, height * model_scale
    if factor == model_scale:
        desc = f"{width}x{height} -> {out_w}x{out_h} ({model_scale}x)"
    elif allowed == (4,):
        desc = (
            f"{width}x{height} -> {out_w}x{out_h} "
            f"(4x; model is 4x-only, {factor:.1f}x would suffice)"
        )
    else:
        desc = (
            f"{width}x{height} -> {out_w}x{out_h} "
            f"({model_scale}x model; {factor:.1f}x minimum needed)"
        )
    if args.dry_run:
        return "would-upscale", desc

    tmp_png = tmp_dir / f"{index}.png"
    run_realesrgan(binary, src, tmp_png, model_scale, args)

    try:
        with Image.open(tmp_png) as upscaled:
            upscaled.load()
            save_image(upscaled, out_path, fmt, exif)
    finally:
        try:
            tmp_png.unlink()
        except OSError:
            pass
    return "upscaled", desc


def confirm_overwrite_nonempty(output_dir: Path, yes: bool) -> bool:
    items = list(output_dir.iterdir())
    if not items:
        return True
    print(
        f"warning: output directory is not empty: {output_dir} "
        f"({len(items)} item{'s' if len(items) != 1 else ''})",
        file=sys.stderr,
    )
    print(
        "Existing files with matching names may be overwritten.",
        file=sys.stderr,
    )
    if yes:
        print("Proceeding anyway (--yes).", file=sys.stderr)
        return True
    try:
        answer = input("Continue? [y/N] ").strip().lower()
    except EOFError:
        answer = ""
    return answer in ("y", "yes")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="upscale-all",
        description=(
            "Upscale every image under INPUT_DIR with Real-ESRGAN ncnn-vulkan "
            "until both dimensions reach the minimum resolution. Images "
            "already at or above the minimum are copied unchanged."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  upscale_all.py ./pics ./out\n"
            "  upscale_all.py ./pics ./pics            # in-place, outputs upscaled_*\n"
            "  upscale_all.py ./pics ./out -r 1080p\n"
            "  upscale_all.py ./pics ./out -r 2560,1440\n"
        ),
    )
    p.add_argument("input_dir", type=Path, help="directory containing images")
    p.add_argument("output_dir", type=Path, help="directory to write results to")
    p.add_argument(
        "-r",
        "--min-resolution",
        default="4k",
        type=parse_resolution,
        metavar="RES",
        help=(
            "minimum resolution: preset (480p, 720p, 1080p/fhd, 1440p/2k/qhd, "
            "4k/uhd, 5k, 8k) or WIDTHxHEIGHT / WIDTH,HEIGHT (default: 4k)"
        ),
    )
    p.add_argument(
        "--realesrgan",
        metavar="PATH",
        help=(
            "path to realesrgan-ncnn-vulkan binary "
            "(default: $REALESRGAN_BIN or 'realesrgan-ncnn-vulkan' on PATH)"
        ),
    )
    p.add_argument("-n", "--model", help="Real-ESRGAN model name (passed as -n)")
    p.add_argument(
        "--model-dir", type=Path, help="directory containing model files (passed as -m)"
    )
    p.add_argument(
        "-t", "--tile-size", type=int, help="tile size, 0=auto (passed as -t)"
    )
    p.add_argument("-g", "--gpu-id", type=int, help="GPU device id (passed as -g)")
    p.add_argument(
        "-x", "--tta", action="store_true", help="enable TTA mode (slower, passed as -x)"
    )
    p.add_argument(
        "--no-recursive", action="store_true", help="only process top-level images"
    )
    p.add_argument(
        "-y", "--yes", action="store_true", help="proceed without prompting if output dir is non-empty"
    )
    p.add_argument(
        "--dry-run", action="store_true", help="show planned actions without writing anything"
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    input_dir: Path = args.input_dir
    output_dir: Path = args.output_dir

    if not input_dir.exists():
        parser.error(f"input directory does not exist: {input_dir}")
    if not input_dir.is_dir():
        parser.error(f"input path is not a directory: {input_dir}")
    if output_dir.exists() and not output_dir.is_dir():
        parser.error(f"output path exists and is not a directory: {output_dir}")
    if args.model:
        args.model = args.model.strip() or None
    binary = resolve_binary(args.realesrgan)
    target = args.min_resolution
    in_place = output_dir.resolve() == input_dir.resolve()
    model_name = args.model or DEFAULT_MODEL
    model_scales = MODEL_SCALES.get(model_name, (4,))
    if model_scales == (4,):
        print(
            f"Model {model_name!r} is 4x-only; upscaled images will be 4x "
            "their original dimensions.",
            flush=True,
        )

    images = collect_images(
        input_dir, output_dir, recursive=not args.no_recursive, in_place=in_place
    )
    if not images:
        print(f"No images found under {input_dir}")
        return 0

    print(
        f"Found {len(images)} image{'s' if len(images) != 1 else ''}; "
        f"minimum resolution {target[0]}x{target[1]}"
        + (" (in-place: outputs named 'upscaled_*')" if in_place else ""),
        flush=True,
    )

    if not args.dry_run:
        if output_dir.exists():
            if not confirm_overwrite_nonempty(output_dir, args.yes):
                print("Aborted; nothing was written.")
                return 1
        else:
            output_dir.mkdir(parents=True, exist_ok=True)

    counts = {"upscaled": 0, "copied": 0, "would-upscale": 0, "failed": 0}
    total = len(images)

    with tempfile.TemporaryDirectory(prefix="upscale-all-") as tmp:
        tmp_dir = Path(tmp)
        for i, src in enumerate(images, start=1):
            rel = src.relative_to(input_dir)
            label = str(rel)
            try:
                action, detail = process_one(
                    src=src,
                    rel=rel,
                    output_dir=output_dir,
                    target=target,
                    in_place=in_place,
                    binary=binary,
                    args=args,
                    tmp_dir=tmp_dir,
                    index=i,
                )
                counts[action] += 1
                verb = {
                    "upscaled": "upscaled",
                    "copied": "copied unchanged",
                    "would-upscale": "would upscale",
                }[action]
                print(f"[{i}/{total}] {label}: {verb} — {detail}", flush=True)
            except Exception as exc:  # noqa: BLE001
                counts["failed"] += 1
                print(f"[{i}/{total}] {label}: FAILED — {exc}", file=sys.stderr, flush=True)

    if args.dry_run:
        print(
            f"Dry run: {counts['would-upscale']} would be upscaled, "
            f"{counts['copied']} would be copied unchanged, "
            f"{counts['failed']} failed."
        )
    else:
        print(
            f"Done: {counts['upscaled']} upscaled, {counts['copied']} copied unchanged, "
            f"{counts['failed']} failed."
        )
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
