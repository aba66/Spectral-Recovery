from __future__ import annotations

import argparse
import json
from pathlib import Path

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

"""
初始验证用：
python code/preprocessing/qs_lsc_to_9ch.py \
  --input dataset/origin/shiwai1 \
  --output-dir dataset/shiwai1 \
  --lsc-path code/preprocessing/lsc_3x3_d50.npz \
  --no-raw
其它参数使用默认值，具体查看parse_args函数和命令行帮助信息。

处理整个数据集用：
python code/preprocessing/qs_lsc_to_9ch.py \
  --input dataset/origin/shiwai1 \
  --output-dir dataset/shiwai1 \
  --lsc-path code/preprocessing/lsc_3x3_d50.npz \
  --no-raw \
  --no-png \
  --no-lsc-vis
"""


def parse_mima(mima_str: str) -> np.ndarray:
    parts = [p.strip() for p in mima_str.split(",") if p.strip()]
    if len(parts) != 9:
        raise ValueError(f"--mima must have 9 comma-separated numbers, got {len(parts)}")
    mima = np.array([float(x) for x in parts], dtype=np.float32)
    if np.any(mima == 0):
        raise ValueError("--mima contains 0, which would cause division by zero")
    return mima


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


def read_qs_as_raw2d(
    qs_path: Path,
    height: int,
    width: int,
    header_u16: int,
) -> np.ndarray:
    data = np.fromfile(str(qs_path), dtype=np.uint16)
    need = int(header_u16) + int(height) * int(width)
    if data.size < need:
        raise ValueError(
            f"{qs_path}: file too small, got {data.size} uint16 values, need at least {need}"
        )
    return data[header_u16 : header_u16 + height * width].reshape(height, width)


def crop_and_align(raw2d: np.ndarray, top_unused: int, right_unused: int) -> np.ndarray:
    cropped = raw2d[top_unused:, : raw2d.shape[1] - right_unused]
    h3 = (cropped.shape[0] // 3) * 3
    w3 = (cropped.shape[1] // 3) * 3
    return cropped[:h3, :w3]


def load_lsc_gain_maps(lsc_path: Path) -> list[np.ndarray]:
    data = np.load(str(lsc_path), allow_pickle=True)

    if "num_channels" not in data:
        raise RuntimeError("LSC file is missing num_channels")

    num_channels = int(data["num_channels"])
    if num_channels != 9:
        raise RuntimeError(f"Expected 9 LSC channels, got {num_channels}")

    lsc_gain_maps = []
    for idx in range(9):
        key = f"lsc_ch{idx}"
        if key not in data:
            raise RuntimeError(f"LSC file is missing key: {key}")
        lsc_gain_maps.append(data[key].astype(np.float32))
    return lsc_gain_maps


def split_3x3_channels(raw2d: np.ndarray) -> list[np.ndarray]:
    chans = []
    for dy in range(3):
        for dx in range(3):
            chans.append(raw2d[dy::3, dx::3])
    return chans


def merge_3x3_channels(chans: list[np.ndarray], out_shape: tuple[int, int]) -> np.ndarray:
    raw = np.zeros(out_shape, dtype=chans[0].dtype)
    idx = 0
    for dy in range(3):
        for dx in range(3):
            raw[dy::3, dx::3] = chans[idx]
            idx += 1
    return raw


def apply_lsc_gain_maps(
    raw2d: np.ndarray,
    lsc_gain_maps: list[np.ndarray],
    black_level: float,
    bit_depth: int,
) -> np.ndarray:
    raw = np.clip(raw2d.astype(np.float32) - float(black_level), 0.0, None)
    chans = split_3x3_channels(raw)
    max_val = float((1 << bit_depth) - 1)

    for idx, gain in enumerate(lsc_gain_maps):
        if chans[idx].shape != gain.shape:
            raise ValueError(
                f"Channel {idx} shape mismatch: raw {chans[idx].shape}, lsc {gain.shape}"
            )
        chans[idx] *= gain
        chans[idx] = np.clip(chans[idx], 0.0, max_val)

    corrected = merge_3x3_channels(chans, raw.shape)
    return np.round(corrected).astype(np.uint16)


def apply_mima_to_raw2d(raw2d: np.ndarray, mima: np.ndarray) -> np.ndarray:
    h, w = raw2d.shape
    row_mod = ((h - 1 - np.arange(h)) % 3).astype(np.int32)
    col_mod = (np.arange(w) % 3).astype(np.int32)
    ii = 3 * row_mod[:, None] + col_mod[None, :]
    denom = mima[ii] * 64.0
    corrected = np.rint(raw2d.astype(np.float32) / denom)
    corrected = np.clip(corrected, 0.0, np.iinfo(np.uint16).max)
    return corrected.astype(np.uint16)


def raw2d_to_9ch_cube(raw2d: np.ndarray) -> np.ndarray:
    h, w = raw2d.shape
    if h % 3 != 0 or w % 3 != 0:
        raise ValueError(f"raw2d shape must be divisible by 3, got {raw2d.shape}")
    hh = h // 3
    ww = w // 3
    return raw2d.reshape(hh, 3, ww, 3).transpose(0, 2, 1, 3).reshape(hh, ww, 9)


def to_preview_8bit(ch16: np.ndarray) -> np.ndarray:
    x = ch16.astype(np.float32)
    mn = float(x.min())
    mx = float(x.max())
    if mx <= mn:
        return np.zeros_like(ch16, dtype=np.uint8)
    x = (x - mn) * 255.0 / (mx - mn)
    return np.clip(x, 0, 255).astype(np.uint8)


def to_percentile_preview_8bit(
    image: np.ndarray,
    lower_pct: float = 1.0,
    upper_pct: float = 99.0,
) -> np.ndarray:
    x = image.astype(np.float32)
    lo = float(np.percentile(x, lower_pct))
    hi = float(np.percentile(x, upper_pct))
    if hi <= lo:
        return to_preview_8bit(x)
    x = np.clip((x - lo) * 255.0 / (hi - lo), 0.0, 255.0)
    return x.astype(np.uint8)


def save_image_uint8(image: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if _HAS_CV2:
        if image.ndim == 3 and image.shape[2] == 3:
            cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        else:
            cv2.imwrite(str(path), image)
        return
    if not _HAS_PIL:
        raise RuntimeError("Neither OpenCV nor Pillow is available, cannot save images.")
    if image.ndim == 3 and image.shape[2] == 3:
        Image.fromarray(image, mode="RGB").save(str(path))
    else:
        Image.fromarray(image, mode="L").save(str(path))


def make_signed_heatmap(data: np.ndarray) -> np.ndarray:
    vmax = float(np.max(np.abs(data)))
    if vmax <= 1e-6:
        gray = np.full(data.shape, 127, dtype=np.uint8)
        return np.stack([gray, gray, gray], axis=-1)

    norm = np.clip((data / vmax + 1.0) * 127.5, 0.0, 255.0).astype(np.uint8)
    if _HAS_CV2:
        return cv2.cvtColor(cv2.applyColorMap(norm, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)

    rgb = np.zeros((*norm.shape, 3), dtype=np.uint8)
    rgb[..., 0] = norm
    rgb[..., 2] = 255 - norm
    rgb[..., 1] = 255 - np.abs(norm.astype(np.int16) - 127) * 2
    return rgb


def make_positive_heatmap(data: np.ndarray) -> np.ndarray:
    img8 = to_percentile_preview_8bit(data)
    if _HAS_CV2:
        return cv2.cvtColor(cv2.applyColorMap(img8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    return np.stack([img8, img8, img8], axis=-1)


def make_3x3_montage(channels: list[np.ndarray], tile_gap: int = 8) -> np.ndarray:
    if len(channels) != 9:
        raise ValueError(f"Expected 9 channels for montage, got {len(channels)}")
    h, w = channels[0].shape[:2]
    is_rgb = channels[0].ndim == 3
    if is_rgb:
        canvas = np.zeros((h * 3 + tile_gap * 2, w * 3 + tile_gap * 2, 3), dtype=np.uint8)
    else:
        canvas = np.zeros((h * 3 + tile_gap * 2, w * 3 + tile_gap * 2), dtype=np.uint8)

    idx = 0
    for row in range(3):
        for col in range(3):
            y0 = row * (h + tile_gap)
            x0 = col * (w + tile_gap)
            canvas[y0 : y0 + h, x0 : x0 + w] = channels[idx]
            idx += 1
    return canvas


def ensure_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    return np.stack([image, image, image], axis=-1)


def save_lsc_visualizations(
    cropped_raw: np.ndarray,
    lsc_raw: np.ndarray,
    vis_dir: Path,
    base_name: str,
    black_level: float,
) -> dict[str, str]:
    vis_dir.mkdir(parents=True, exist_ok=True)

    raw_before = np.clip(cropped_raw.astype(np.float32) - float(black_level), 0.0, None)
    raw_after = lsc_raw.astype(np.float32)
    raw_delta = raw_after - raw_before
    raw_gain = raw_after / np.clip(raw_before, 1.0, None)

    whole_before_path = vis_dir / f"{base_name}_before_lsc_raw2d.png"
    whole_after_path = vis_dir / f"{base_name}_after_lsc_raw2d.png"
    whole_delta_path = vis_dir / f"{base_name}_lsc_delta_heatmap.png"
    whole_gain_path = vis_dir / f"{base_name}_lsc_gain_heatmap.png"

    save_image_uint8(to_percentile_preview_8bit(raw_before), whole_before_path)
    save_image_uint8(to_percentile_preview_8bit(raw_after), whole_after_path)
    save_image_uint8(make_signed_heatmap(raw_delta), whole_delta_path)
    save_image_uint8(make_positive_heatmap(raw_gain), whole_gain_path)

    before_chans = split_3x3_channels(raw_before)
    after_chans = split_3x3_channels(raw_after)
    delta_chans = [aft - bef for bef, aft in zip(before_chans, after_chans)]
    gain_chans = [aft / np.clip(bef, 1.0, None) for bef, aft in zip(before_chans, after_chans)]

    before_montage = make_3x3_montage([to_percentile_preview_8bit(ch) for ch in before_chans])
    after_montage = make_3x3_montage([to_percentile_preview_8bit(ch) for ch in after_chans])
    delta_montage = make_3x3_montage([make_signed_heatmap(ch) for ch in delta_chans])
    gain_montage = make_3x3_montage([make_positive_heatmap(ch) for ch in gain_chans])

    montage_before_path = vis_dir / f"{base_name}_before_lsc_3x3_montage.png"
    montage_after_path = vis_dir / f"{base_name}_after_lsc_3x3_montage.png"
    montage_delta_path = vis_dir / f"{base_name}_lsc_delta_3x3_montage.png"
    montage_gain_path = vis_dir / f"{base_name}_lsc_gain_3x3_montage.png"

    save_image_uint8(before_montage, montage_before_path)
    save_image_uint8(after_montage, montage_after_path)
    save_image_uint8(delta_montage, montage_delta_path)
    save_image_uint8(gain_montage, montage_gain_path)

    summary_montage = np.concatenate(
        [
            ensure_rgb(before_montage),
            ensure_rgb(after_montage),
            ensure_rgb(delta_montage),
            ensure_rgb(gain_montage),
        ],
        axis=1,
    )
    summary_path = vis_dir / f"{base_name}_lsc_verification_summary.png"
    save_image_uint8(summary_montage, summary_path)

    return {
        "whole_before": str(whole_before_path),
        "whole_after": str(whole_after_path),
        "whole_delta": str(whole_delta_path),
        "whole_gain": str(whole_gain_path),
        "montage_before": str(montage_before_path),
        "montage_after": str(montage_after_path),
        "montage_delta": str(montage_delta_path),
        "montage_gain": str(montage_gain_path),
        "summary": str(summary_path),
    }


def save_preview_pngs(cube: np.ndarray, gray_png_dir: Path, base_name: str) -> None:
    if not _HAS_CV2 and not _HAS_PIL:
        print("[WARN] Neither OpenCV nor Pillow is available, skip PNG export.")
        return

    gray_png_dir.mkdir(parents=True, exist_ok=True)
    for c in range(9):
        ch8 = to_preview_8bit(cube[:, :, c])
        png_path = gray_png_dir / f"{base_name}_ch{c:02d}_8bit.png"
        if _HAS_CV2:
            cv2.imwrite(str(png_path), ch8)
        else:
            Image.fromarray(ch8, mode="L").save(str(png_path))


def build_sample_output_dir(input_root: Path, qs_path: Path, output_dir: Path) -> Path:
    if input_root.is_file():
        return output_dir / qs_path.stem
    rel_parent = qs_path.parent.relative_to(input_root)
    # return output_dir / rel_parent / qs_path.stem
    return output_dir

def process_one(
    qs_path: Path,
    input_root: Path,
    output_dir: Path,
    lsc_gain_maps: list[np.ndarray],
    mima: np.ndarray,
    raw_height: int,
    raw_width: int,
    qs_header_u16: int,
    top_unused: int,
    right_unused: int,
    black_level: float,
    bit_depth: int,
    save_raw: bool,
    save_png: bool,
    gray_png_root: Path | None,
    save_lsc_vis: bool,
    lsc_vis_root: Path | None,
) -> dict[str, object]:
    raw_from_qs = read_qs_as_raw2d(
        qs_path=qs_path,
        height=raw_height,
        width=raw_width,
        header_u16=qs_header_u16,
    )
    cropped_raw = crop_and_align(raw_from_qs, top_unused=top_unused, right_unused=right_unused)
    lsc_raw = apply_lsc_gain_maps(
        raw2d=cropped_raw,
        lsc_gain_maps=lsc_gain_maps,
        black_level=black_level,
        bit_depth=bit_depth,
    )
    raw_after_mima = apply_mima_to_raw2d(lsc_raw, mima=mima)
    cube = raw2d_to_9ch_cube(raw_after_mima)

    sample_out_dir = build_sample_output_dir(input_root=input_root, qs_path=qs_path, output_dir=output_dir)
    sample_out_dir.mkdir(parents=True, exist_ok=True)

    lsc_raw_path = sample_out_dir / f"{qs_path.stem}_lsc.raw"
    cube_path = sample_out_dir / f"{qs_path.stem}_lsc_9ch.npy"
    raw_after_mima_path = sample_out_dir / f"{qs_path.stem}_lsc_mima.raw"

    if save_raw:
        lsc_raw.tofile(str(lsc_raw_path))
        raw_after_mima.tofile(str(raw_after_mima_path))
    np.save(str(cube_path), cube)

    png_dir = None
    if save_png:
        png_dir = (
            gray_png_root / qs_path.stem / "gray_png"
            if gray_png_root is not None
            else sample_out_dir / "gray_png"
        )
        save_preview_pngs(cube, png_dir, qs_path.stem)

    lsc_vis_paths = None
    if save_lsc_vis:
        lsc_vis_dir = (
            lsc_vis_root / qs_path.stem / "lsc_vis"
            if lsc_vis_root is not None
            else sample_out_dir / "lsc_vis"
        )
        lsc_vis_paths = save_lsc_visualizations(
            cropped_raw=cropped_raw,
            lsc_raw=lsc_raw,
            vis_dir=lsc_vis_dir,
            base_name=qs_path.stem,
            black_level=black_level,
        )

    return {
        "input_qs": str(qs_path),
        "cropped_raw_shape": [int(x) for x in cropped_raw.shape],
        "lsc_raw": str(lsc_raw_path) if save_raw else None,
        "lsc_mima_raw": str(raw_after_mima_path) if save_raw else None,
        "cube_npy": str(cube_path),
        "gray_png_dir": str(png_dir) if png_dir is not None else None,
        "lsc_vis": lsc_vis_paths,
        "cube_min": int(cube.min()),
        "cube_max": int(cube.max()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert .qs to LSC-corrected 9-channel cubes."
    )
    parser.add_argument("--input", type=Path, required=True, help="A .qs file or a directory containing .qs files.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for processed results.")
    parser.add_argument("--lsc-path", type=Path, required=True, help="Path to the 9-channel LSC npz file.")
    parser.add_argument(
        "--mima",
        default="1,1,1,1,1,1,1,1,1",
        help="Nine comma-separated mima coefficients used before exporting 9-channel data.",
    )
    parser.add_argument("--raw-height", type=int, default=1200, help="QS payload height.")
    parser.add_argument("--raw-width", type=int, default=1600, help="QS payload width.")
    parser.add_argument(
        "--qs-header-u16",
        type=int,
        default=8,
        help="Number of uint16 words to skip at the beginning of the QS file.",
    )
    parser.add_argument("--top-unused", type=int, default=6, help="Unused rows at the top before 3x3 alignment.")
    parser.add_argument("--right-unused", type=int, default=7, help="Unused columns at the right before 3x3 alignment.")
    parser.add_argument("--black-level", type=float, default=64.0, help="Black level subtracted before applying LSC.")
    parser.add_argument("--bit-depth", type=int, default=10, help="Bit depth used to clip LSC corrected raw.")
    parser.add_argument("--gray-png-dir", type=Path, default=None, help="Optional directory for 9-channel preview PNGs.")
    parser.add_argument("--lsc-vis-dir", type=Path, default=None, help="Optional directory for LSC before/after verification images.")
    parser.add_argument("--no-png", action="store_true", help="Do not export 8-bit channel preview PNGs.")
    parser.add_argument("--no-lsc-vis", action="store_true", help="Do not export LSC verification images.")
    parser.add_argument("--no-raw", action="store_true", help="Do not save intermediate RAW files after LSC/mima correction.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    qs_files = collect_qs_files(args.input)
    lsc_gain_maps = load_lsc_gain_maps(args.lsc_path)
    mima = parse_mima(args.mima)

    results = []
    for idx, qs_path in enumerate(qs_files, start=1):
        try:
            result = process_one(
                qs_path=qs_path,
                input_root=args.input,
                output_dir=args.output_dir,
                lsc_gain_maps=lsc_gain_maps,
                mima=mima,
                raw_height=args.raw_height,
                raw_width=args.raw_width,
                qs_header_u16=args.qs_header_u16,
                top_unused=args.top_unused,
                right_unused=args.right_unused,
                black_level=args.black_level,
                bit_depth=args.bit_depth,
                save_raw=not args.no_raw,
                save_png=not args.no_png,
                gray_png_root=args.gray_png_dir,
                save_lsc_vis=not args.no_lsc_vis,
                lsc_vis_root=args.lsc_vis_dir,
            )
            results.append(result)
            print(
                f"[{idx}/{len(qs_files)}] OK {qs_path} -> {result['cube_npy']} | "
                f"cube min/max = {result['cube_min']}/{result['cube_max']}"
            )
        except Exception as exc:
            print(f"[{idx}/{len(qs_files)}] FAIL {qs_path}: {exc}")

    summary = {
        "num_inputs": len(qs_files),
        "num_success": len(results),
        "lsc_path": str(args.lsc_path),
        "output_dir": str(args.output_dir),
        "results": results,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if len(results) == len(qs_files) else 1


if __name__ == "__main__":
    raise SystemExit(main())
