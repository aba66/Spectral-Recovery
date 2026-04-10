#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
python ./code/ours/qs_to_9ch.py \
  --in_path "./dataset/3-23/10.qs" \
  --mima 1,1,1,1,1,1,1,1,1

"""

import argparse
from pathlib import Path
from typing import Optional
import numpy as np

try:
    import cv2
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False

try:
    from PIL import Image
    _HAS_PIL = True
except Exception:
    _HAS_PIL = False


def parse_mima(mima_str: str) -> np.ndarray:
    parts = [p.strip() for p in mima_str.split(",") if p.strip() != ""]
    if len(parts) != 9:
        raise ValueError(f"--mima must have 9 comma-separated numbers, got {len(parts)}")
    return np.array([float(x) for x in parts], dtype=np.float32)


def read_qs_to_raw2d(
    qs_path: Path,
    mima: np.ndarray,
    h: int = 1200,
    w: int = 1600,
    header_u16: int = 4,
) -> np.ndarray:
    """
    qs -> (H,W) uint16 raw2d (厂商公式)
    """
    if mima.shape != (9,):
        raise ValueError(f"mima must be length 9, got shape={mima.shape}")

    data = np.fromfile(str(qs_path), dtype=np.uint16)

    need = header_u16 + h * w
    if data.size < need:
        raise ValueError(f"{qs_path.name}: file too small. got {data.size} uint16, need >= {need}")

    image = data[header_u16: header_u16 + h * w].reshape(h, w)

    # ii = 3*((h-1-i)%3) + (j%3)
    row_mod = ((h - 1 - np.arange(h)) % 3).astype(np.int32)  # (h,)
    col_mod = (np.arange(w) % 3).astype(np.int32)            # (w,)
    ii = 3 * row_mod[:, None] + col_mod[None, :]             # (h,w), 0..8

    denom = mima[ii] * 64.0
    if np.any(denom == 0):
        raise ValueError("mima contains 0 -> division by zero, please fix mima values.")

    raw2d = np.rint(image.astype(np.float32) / denom).astype(np.uint16)
    return raw2d


def read_raw_u16_to_raw2d(
    raw_path: Path,
    h: int = 1200,
    w: int = 1600,
    header_u16: int = 0,
) -> np.ndarray:
    """
    raw (uint16 container) -> (H,W) uint16 raw2d
    Assume the file already stores raw pixel values (no mima correction).
    """
    data = np.fromfile(str(raw_path), dtype=np.uint16)
    need = header_u16 + h * w
    if data.size < need:
        raise ValueError(f"{raw_path.name}: file too small. got {data.size} uint16, need >= {need}")
    image = data[header_u16: header_u16 + h * w].reshape(h, w)
    return image


def raw2d_to_9ch_cube(raw2d: np.ndarray) -> np.ndarray:
    """
    (H,W) -> (H/3, W/3, 9)
    通道顺序对应 3x3 block 的 flatten 顺序
    """
    h, w = raw2d.shape
    h3 = (h // 3) * 3
    w3 = (w // 3) * 3
    if h3 != h or w3 != w:
        raw2d = raw2d[:h3, :w3]

    H = h3 // 3
    W = w3 // 3
    blocks = raw2d.reshape(H, 3, W, 3).transpose(0, 2, 1, 3)  # (H,W,3,3)
    cube = blocks.reshape(H, W, 9)                            # (H,W,9)
    return cube


def to_preview_8bit(ch16: np.ndarray) -> np.ndarray:
    """
    把一个通道 uint16 图拉伸到 8-bit 预览图，确保可视化不发黑。
    """
    x = ch16.astype(np.float32)
    mn, mx = float(x.min()), float(x.max())
    if mx <= mn:
        return np.zeros_like(ch16, dtype=np.uint8)
    x = (x - mn) * 255.0 / (mx - mn)
    return np.clip(x, 0, 255).astype(np.uint8)


def save_cube_outputs(
    cube: np.ndarray,
    out_dir_for_this_qs: Path,
    gray_png_dir: Path,
    base_name: str,
    save_png: bool = True,
):
    """
    保存：
      - out_dir/<qs_stem>/<qs_stem>_cube.npy
      - <qs所在目录>/gray_png/<qs_stem>_ch00_8bit.png ... ch08_8bit.png
    """
    out_dir_for_this_qs.mkdir(parents=True, exist_ok=True)

    npy_path = out_dir_for_this_qs / f"{base_name}_cube.npy"
    np.save(str(npy_path), cube)

    if save_png:
        if not _HAS_CV2 and not _HAS_PIL:
            print("[WARN] Neither OpenCV(cv2) nor Pillow(PIL) is available, skip PNG export. (Still saved .npy)")
            return

        gray_png_dir.mkdir(parents=True, exist_ok=True)
        for c in range(9):
            ch16 = cube[:, :, c]

            # 8-bit 预览 PNG（保证能看见）
            ch8 = to_preview_8bit(ch16)
            p8 = gray_png_dir / f"{base_name}_ch{c:02d}_8bit.png"
            if _HAS_CV2:
                cv2.imwrite(str(p8), ch8)
            else:
                Image.fromarray(ch8, mode="L").save(str(p8))


def process_input_path(
    in_path: Path,
    out_dir: Path,
    gray_png_root: Optional[Path],
    mima: np.ndarray,
    raw_height: int,
    raw_width: int,
    header_u16: int,
    raw_header_u16: int,
    save_png: bool = True,
):
    in_path = Path(in_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if in_path.is_file():
        if in_path.suffix.lower() not in [".qs", ".raw"]:
            raise ValueError(f"Input file must be .qs or .raw, got: {in_path}")
        input_files = [in_path]
    elif in_path.is_dir():
        input_files = sorted(list(in_path.glob("*.qs")) + list(in_path.glob("*.raw")))
        if not input_files:
            raise FileNotFoundError(f"No .qs or .raw files found in: {in_path}")
    else:
        raise FileNotFoundError(f"Input path not found: {in_path}")

    for k, input_path in enumerate(input_files, 1):
        try:
            suffix = input_path.suffix.lower()
            if suffix == ".qs":
                raw2d = read_qs_to_raw2d(
                    input_path,
                    mima=mima,
                    h=raw_height,
                    w=raw_width,
                    header_u16=header_u16,
                )
            elif suffix == ".raw":
                raw2d = read_raw_u16_to_raw2d(
                    input_path,
                    h=raw_height,
                    w=raw_width,
                    header_u16=raw_header_u16,
                )
            else:
                raise ValueError(f"Unsupported input suffix: {input_path}")
            cube = raw2d_to_9ch_cube(raw2d)

            qs_out_dir = out_dir / input_path.stem
            gray_png_dir = gray_png_root if gray_png_root is not None else (input_path.parent / "gray_png")
            save_cube_outputs(
                cube,
                qs_out_dir,
                gray_png_dir=gray_png_dir,
                base_name=input_path.stem,
                save_png=save_png,
            )

            print(
                f"[{k}/{len(input_files)}] OK  {input_path.name} -> cube:{qs_out_dir}, png:{gray_png_dir} | "
                f"cube min/max = {int(cube.min())}/{int(cube.max())}"
            )
        except Exception as e:
            print(f"[{k}/{len(input_files)}] FAIL {input_path.name}: {e}")


def main():
    ap = argparse.ArgumentParser(
        description=".qs/.raw -> 9-channel cube; PNG previews are saved to <input_file_dir>/gray_png/."
    )
    ap.add_argument(
        "--in_path",
        "--in_dir",
        dest="in_path",
        required=True,
        help="输入路径：可以是单个 .qs/.raw 文件，也可以是包含多个 .qs/.raw 的目录",
    )
    ap.add_argument(
        "--out_dir",
        default=None,
        help="输出目录：保存每个样本的 *_cube.npy 子文件夹结果；不传则默认用输入目录（文件输入则用文件所在目录）",
    )
    ap.add_argument(
        "--gray_png_dir",
        default=None,
        help="灰度 PNG 输出目录；不传则默认保存到输入目录下的 gray_png",
    )
    ap.add_argument(
        "--mima",
        default="1,1,1,1,1,1,1,1,1",
        help="9个校正系数，逗号分隔（按厂商给的 mima 填）",
    )
    ap.add_argument("--raw_height", type=int, default=1200, help="输入 RAW/QS 高度")
    ap.add_argument("--raw_width", type=int, default=1600, help="输入 RAW/QS 宽度")
    ap.add_argument(
        "--header_u16",
        type=int,
        default=4,
        help="QS header (uint16 个数). If the QS header is 8 bytes, use 4 here.",
    )
    ap.add_argument("--raw_header_u16", type=int, default=0, help="RAW header (uint16 个数)")
    ap.add_argument("--no_png", action="store_true", help="不导出PNG，只保存 *_cube.npy")
    args = ap.parse_args()

    mima = parse_mima(args.mima)
    input_path = Path(args.in_path)
    out_dir = Path(args.out_dir) if args.out_dir else (input_path if input_path.is_dir() else input_path.parent)
    gray_png_root = Path(args.gray_png_dir) if args.gray_png_dir else None
    process_input_path(
        input_path,
        out_dir,
        gray_png_root=gray_png_root,
        mima=mima,
        raw_height=args.raw_height,
        raw_width=args.raw_width,
        header_u16=args.header_u16,
        raw_header_u16=args.raw_header_u16,
        save_png=(not args.no_png),
    )


if __name__ == "__main__":
    main()
