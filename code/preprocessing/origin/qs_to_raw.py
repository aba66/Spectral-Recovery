from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def read_qs_as_raw2d(
    qs_path: Path,
    height: int = 1200,
    width: int = 1600,
    header_u16: int = 8,
) -> np.ndarray:
    data = np.fromfile(str(qs_path), dtype=np.uint16)
    need = int(header_u16) + int(height) * int(width)
    if data.size < need:
        raise ValueError(
            f"{qs_path}: file too small, got {data.size} uint16 values, need at least {need}"
        )
    raw2d = data[header_u16 : header_u16 + height * width].reshape(height, width)
    return raw2d


def build_output_path(
    qs_path: Path,
    output: Path | None,
    output_dir: Path | None,
) -> Path:
    if output is not None:
        return output
    if output_dir is not None:
        return output_dir / f"{qs_path.stem}_from_qs.raw"
    return qs_path.with_name(f"{qs_path.stem}_from_qs.raw")


def convert_one(
    qs_path: Path,
    output_path: Path,
    height: int,
    width: int,
    header_u16: int,
    overwrite: bool,
) -> dict[str, object]:
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output_path}. Use --overwrite to replace it.")

    raw2d = read_qs_as_raw2d(
        qs_path=qs_path,
        height=height,
        width=width,
        header_u16=header_u16,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw2d.astype(np.uint16).tofile(str(output_path))

    return {
        "input_qs": str(qs_path),
        "output_raw": str(output_path),
        "height": int(height),
        "width": int(width),
        "header_u16": int(header_u16),
        "payload_u16": int(raw2d.size),
        "payload_bytes": int(raw2d.size * 2),
    }


def collect_qs_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() != ".qs":
            raise ValueError(f"Expected a .qs file, got: {input_path}")
        return [input_path]

    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    files = sorted(p for p in input_path.rglob("*.qs") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No .qs files found under: {input_path}")
    return files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert vendor .qs to raw uint16 image by skipping the first header_u16 words."
    )
    parser.add_argument("--input", type=Path, required=True, help="A .qs file or a directory containing .qs files.")
    parser.add_argument("--output", type=Path, default=None, help="Output .raw path for single-file conversion.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. For batch conversion, files are saved as *_from_qs.raw.",
    )
    parser.add_argument("--height", type=int, default=1200, help="Raw image height.")
    parser.add_argument("--width", type=int, default=1600, help="Raw image width.")
    parser.add_argument(
        "--header-u16",
        type=int,
        default=8,
        help="Number of uint16 words to skip at the beginning of the .qs file. Default: 8.",
    )
    parser.add_argument("--overwrite", action="store_true", default=False, help="Overwrite existing output files.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    qs_files = collect_qs_files(args.input)

    if args.output is not None and len(qs_files) != 1:
        raise ValueError("--output can only be used when --input is a single .qs file.")

    results = []
    for qs_path in qs_files:
        output_path = build_output_path(
            qs_path=qs_path,
            output=args.output,
            output_dir=args.output_dir,
        )
        result = convert_one(
            qs_path=qs_path,
            output_path=output_path,
            height=args.height,
            width=args.width,
            header_u16=args.header_u16,
            overwrite=args.overwrite,
        )
        results.append(result)

    summary = {
        "num_converted": len(results),
        "header_u16": int(args.header_u16),
        "height": int(args.height),
        "width": int(args.width),
        "results": results,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
