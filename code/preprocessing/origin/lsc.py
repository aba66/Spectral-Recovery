import numpy as np
import os
import glob
import raw_basic as rb
from scipy.ndimage import median_filter

def split_3x3_channels(raw):
    """
    raw: H×W
    return: list of 9 channels, each H/3 × W/3
    """
    chans = []
    for dy in range(3):
        for dx in range(3):
            chans.append(raw[dy::3, dx::3])
    return chans

def merge_3x3_channels(chans, out_shape):
    h, w = out_shape
    raw = np.zeros((h, w), dtype=chans[0].dtype)

    idx = 0
    for dy in range(3):
        for dx in range(3):
            raw[dy::3, dx::3] = chans[idx]
            idx += 1

    return raw

def median_filter_lsc(lsc, ksize=3):
    return median_filter(lsc, size=ksize)

def suppress_outlier_lsc(lsc, ratio_thresh=0.2):
    """
    对每个像素：
    |v - mean(neighbors)| / mean(neighbors) > ratio_thresh
    → 用邻域均值替代
    """
    h, w = lsc.shape
    out = lsc.copy()

    for y in range(1, h-1):
        for x in range(1, w-1):
            nbr = lsc[y-1:y+2, x-1:x+2]
            mean_nbr = nbr.mean()

            if mean_nbr <= 0:
                continue

            if abs(lsc[y, x] - mean_nbr) / mean_nbr > ratio_thresh:
                out[y, x] = mean_nbr

    return out

def compute_black_level(black_imgs):
    """从黑场图像列表中计算 black level（全局平均）"""
    if len(black_imgs) == 0:
        print("⚠ 没有找到 black level 图，跳过 BLC")
        return 0

    stacked = np.stack(black_imgs, axis=0)  # (N, H, W)
    blk_level = int(stacked.mean())
    print(f"✔ 计算得到 black level = {blk_level:.2f}")
    return blk_level

def compute_lsc_map_3x3_raw(
        input_folder, pattern,
        width, height,
        top_unused, right_unused,
        header_bytes,
        byteorder):
    
    raw_files = sorted(glob.glob(os.path.join(input_folder, pattern)))
    if not raw_files:
        raise RuntimeError("未找到 RAW 文件")

    black_files = [f for f in raw_files if "black" in f.lower()]
    normal_files = [f for f in raw_files if f not in black_files]

    print(f"找到暗场图 {len(black_files)} 张")
    print(f"找到普通图 {len(normal_files)} 张\n")

    # =========================
    # 1. black level（全通道共用）
    # =========================
    if black_files:
        blacks = []
        for f in black_files:
            raw = rb.read_raw_uint16(f, width, height, header_bytes, byteorder)
            raw = rb.crop_and_align(raw, top_unused, right_unused)
            blacks.append(raw.astype(np.float32))
        black_level = compute_black_level(blacks)
    else:
        black_level = 64.0

    # =========================
    # 2. 初始化 9 通道 accumulator
    # =========================
    acc = [None] * 9
    cnt = 0

    for f in normal_files:
        raw = rb.read_raw_uint16(f, width, height, header_bytes, byteorder)
        raw = rb.crop_and_align(raw, top_unused, right_unused)
        raw = raw.astype(np.float32) - black_level
        raw = np.clip(raw, 1.0, None)

        chans = split_3x3_channels(raw)

        # ---- 每通道中心归一化 ----
        for i, ch in enumerate(chans):
            h, w = ch.shape
            cy, cx = h // 2, w // 2
            r = 5
            center = ch[cy-r:cy+r, cx-r:cx+r]
            ref = np.mean(center[np.isfinite(center)])
            ch /= max(ref, 1e-6)

            if acc[i] is None:
                acc[i] = np.zeros_like(ch)
            acc[i] += ch

        cnt += 1

    # =========================
    # 3. 生成每通道 LSC
    # =========================
    lsc_gain_maps = []

    for i in range(9):
        mean_map = acc[i] / max(cnt, 1)

        # Step 4：中值滤波
        mean_map = median_filter_lsc(mean_map, ksize=3)

        # Step 5：异常点抑制
        shading = suppress_outlier_lsc(mean_map, ratio_thresh=0.2)

        # 再中心归一
        h, w = shading.shape
        cy, cx = h // 2, w // 2
        center = shading[cy-5:cy+5, cx-5:cx+5]
        shading /= max(center.mean(), 1e-6)

        # gain map
        gain = 1.0 / np.clip(shading, 1e-6, None)
        gain /= gain[cy-5:cy+5, cx-5:cx+5].mean()

        print("LSC map 计算完成，shape =", gain.shape)

        lsc_gain_maps.append(gain)

    print("生成 9 张 3×3 多光谱 LSC 表")

    return lsc_gain_maps, black_level

# 该函数并未被使用，仅作为示例
def apply_lsc_3x3_raw(
        raw_path,
        lsc_gain_maps,          # list of 9 gain maps
        width, height,
        top_unused, right_unused,
        header_bytes,
        byteorder,
        black_level,
        bit_depth=10):

    # =========================
    # 1. 读 RAW
    # =========================
    raw = rb.read_raw_uint16(
        raw_path, width, height,
        header_bytes, byteorder
    )

    # =========================
    # 2. crop & align（关键）
    # =========================
    raw = rb.crop_and_align(raw, top_unused, right_unused)

    raw = raw.astype(np.float32)

    # =========================
    # 3. black level correction
    # =========================
    raw -= black_level
    raw = np.clip(raw, 0.0, None)

    # =========================
    # 4. 拆 3×3 通道
    # =========================
    chans = split_3x3_channels(raw)

    assert len(chans) == 9
    assert len(lsc_gain_maps) == 9

    max_val = (1 << bit_depth) - 1 # 1023

    # =========================
    # 5. 每通道 LSC 矫正
    # =========================
    for i in range(9):
        gain = lsc_gain_maps[i]

        if chans[i].shape != gain.shape:
            raise ValueError(
                f"通道 {i} 尺寸不匹配: "
                f"raw {chans[i].shape}, lsc {gain.shape}"
            )

        chans[i] *= gain
        chans[i] = np.clip(chans[i], 0, max_val)

    # =========================
    # 6. 合并回 RAW
    # =========================
    raw_corr = merge_3x3_channels(chans, raw.shape)

    return raw_corr

def save_lsc_gain_maps(
        save_path,
        lsc_gain_maps,
        pattern="3x3",
        note=""
    ):
    """
    保存 3×3 多光谱 LSC gain maps

    lsc_gain_maps: list of 9 (Hc, Wc) float32 arrays
    """

    import numpy as np

    assert len(lsc_gain_maps) == 9, "必须是 9 张 LSC 表"

    data = {}
    for i, gain in enumerate(lsc_gain_maps):
        data[f"lsc_ch{i}"] = gain.astype(np.float32)

    data["pattern"] = np.array(pattern)
    data["num_channels"] = np.array(9, dtype=np.int32)
    data["note"] = np.array(note)

    np.savez_compressed(save_path, **data)

    print(f"LSC gain maps 已保存到: {save_path}")


def apply_lsc_gain_maps(load_path, raw, bit_depth=10, save_debug=False):
    """
    读取并应用 3×3 多光谱 LSC gain maps
    """

    data = np.load(load_path, allow_pickle=True)

    if "num_channels" not in data:
        raise RuntimeError("LSC 文件缺少 num_channels 字段")

    num_channels = int(data["num_channels"])
    if num_channels != 9:
        raise RuntimeError(f"期望 9 通道 LSC，实际是 {num_channels}")

    lsc_gain_maps = []
    for i in range(num_channels):
        key = f"lsc_ch{i}"
        if key not in data:
            raise RuntimeError(f"缺少 {key}")
        lsc_gain_maps.append(data[key])

    pattern = str(data["pattern"]) if "pattern" in data else "unknown"

    print(f"成功加载 LSC: {num_channels} 通道, pattern={pattern}")

    chans = split_3x3_channels(raw)

    assert len(chans) == 9
    assert len(lsc_gain_maps) == 9

    max_val = (1 << bit_depth) - 1 # 1023

    # =========================
    # 5. 每通道 LSC 矫正
    # =========================
    for i in range(9):
        gain = lsc_gain_maps[i]

        if chans[i].shape != gain.shape:
            raise ValueError(
                f"通道 {i} 尺寸不匹配: "
                f"raw {chans[i].shape}, lsc {gain.shape}"
            )

        chans[i] *= gain
        chans[i] = np.clip(chans[i], 0, max_val)

    # =========================
    # 6. 合并回 RAW
    # =========================
    raw_corr = merge_3x3_channels(chans, raw.shape)
    corrected_u16 = np.round(raw_corr).astype(np.uint16)

    if save_debug:
        debug_folder = os.path.dirname(load_path)
        debug_path = os.path.join(debug_folder, "lsc_applied_raw.raw")
        corrected_u16.tofile(debug_path)
        print(f"应用 LSC 后的 RAW 已保存到: {debug_path}")

    return corrected_u16

def evaluate_lsc_radial(corrected_img, center=None, mask=None):
    """
    计算中心到边缘的径向均值曲线
    corrected_img: H x W
    center: (cy, cx)
    mask: bool array
    """
    H, W = corrected_img.shape
    cy, cx = (H//2, W//2) if center is None else center

    Y, X = np.indices((H, W))
    R = np.sqrt((X - cx)**2 + (Y - cy)**2)
    R = R.astype(int)

    max_r = R.max()
    radial_mean = np.zeros(max_r+1)
    for r in range(max_r+1):
        if mask is not None:
            pixels = corrected_img[(R==r) & mask]
        else:
            pixels = corrected_img[R==r]
        radial_mean[r] = pixels.mean() if len(pixels) > 0 else np.nan
    return radial_mean

def evaluate_lsc_pixel_change_per_channel(raw_before, raw_after, eps=1e-6):
    """
    返回每个通道像素变化统计：
    - ratio_mean/std/min/max
    - diff_mean/std
    """
    chans_before = split_3x3_channels(raw_before)
    chans_after  = split_3x3_channels(raw_after)

    stats = []
    for i in range(9):
        b = chans_before[i].astype(np.float32)
        a = chans_after[i].astype(np.float32)

        ratio = a / np.clip(b, eps, None)
        diff  = a - b

        stats.append({
            "channel": i,
            "ratio_mean": np.mean(ratio),
            "ratio_std":  np.std(ratio),
            "ratio_min":  np.min(ratio),
            "ratio_max":  np.max(ratio),
            "diff_mean":  np.mean(diff),
            "diff_std":   np.std(diff)
        })
    return stats

def evaluate_lsc_radial_per_channel(raw_before, raw_after, center=None, mask=None):
    """
    每个通道矫正前/后径向曲线
    """
    chans_before = split_3x3_channels(raw_before)
    chans_after  = split_3x3_channels(raw_after)

    results = []
    for i in range(9):
        rb = evaluate_lsc_radial(chans_before[i], center=center, mask=mask)
        ra = evaluate_lsc_radial(chans_after[i],  center=center, mask=mask)
        results.append({
            "channel": i,
            "radial_before": rb,
            "radial_after": ra
        })
    return results


import matplotlib.pyplot as plt

def plot_lsc_evaluation(raw_before, raw_after, save_folder="lsc_eval"):
    os.makedirs(save_folder, exist_ok=True)

    # 1. 径向曲线
    radial_results = evaluate_lsc_radial_per_channel(raw_before, raw_after)
    for r in radial_results:
        ch = r["channel"]
        plt.figure()
        plt.plot(r["radial_before"], label="before")
        plt.plot(r["radial_after"],  label="after")
        plt.xlabel("Radius (pixels)")
        plt.ylabel("Intensity")
        plt.title(f"Channel {ch} Radial Profile")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(save_folder, f"radial_channel{ch}.png"), dpi=150)
        plt.close()

    # 2. 像素变化热图
    chans_before = split_3x3_channels(raw_before)
    chans_after  = split_3x3_channels(raw_after)
    for i in range(9):
        b = chans_before[i].astype(np.float32)
        a = chans_after[i].astype(np.float32)
        ratio = a / np.clip(b, 1e-6, None)
        diff  = a - b

        plt.figure()
        plt.imshow(ratio, cmap="jet")
        plt.colorbar()
        plt.title(f"Channel {i} Ratio After/Before")
        plt.savefig(os.path.join(save_folder, f"ratio_channel{i}.png"), dpi=150)
        plt.close()

        plt.figure()
        plt.imshow(diff, cmap="bwr")
        plt.colorbar()
        plt.title(f"Channel {i} Difference After-Before")
        plt.savefig(os.path.join(save_folder, f"diff_channel{i}.png"), dpi=150)
        plt.close()

if __name__ == "__main__":
    # ------------- 用户可修改的参数 -------------
    input_folder = "/home/tanliangcheng/MutilSpectral_venv/data/LSC标定/0126_lsc_calib/0126_qiushi_lsc"      # 输入 raw 文件夹（包含 .raw 文件）
    # input_folder = "../2026.01.15-单色仪采图-光谱响应曲线标定/LSC标定"      # 输入 raw 文件夹（包含 .raw 文件）
    pattern = "*.raw"                  # 匹配模式，例如 "*.raw" 或 "*.bin"
    width = 1600                       # 原始 raw 宽度
    height = 1200                      # 原始 raw 高度
    top_unused = 6                     # 顶部未使用行数
    right_unused = 7                   # 右侧未使用列数
    header_bytes = 0                   # raw 文件开头的 header 字节数（如有则修改）
    byteorder = 'little'               # 'little' 或 'big'，根据文件字节序设置
    origin = (0, 0)                    # mosaic 起始偏移 (row_offset, col_offset)，若不确定保持 (0,0)
    out_folder = "./HSI_out"      # 输出目录
    save_tiff = True                  # 是否同时保存为 16-bit TIFF（需 tifffile）
    save_spz = False                   # 是否保存为压缩 npz 文件
    # --------------------------------------------

    # lsc calibration
    lsc_npz_path = f"{input_folder}/lsc_3x3_d50.npz"
    lsc_map, black_level = compute_lsc_map_3x3_raw(input_folder, pattern,
                                                    width, height,
                                                    top_unused, right_unused,
                                                    header_bytes, byteorder)
    save_lsc_gain_maps(lsc_npz_path,
                        lsc_map,
                        note="D50, 50 frames, median")

    # lsc application example and evaluation
    # input_raw_path = f"{input_folder}/03_02_04_9D_P0126105945.raw"
    # raw = rb.read_raw_uint16(input_raw_path, width, height, header_bytes, byteorder)
    # raw = rb.crop_and_align(raw, top_unused, right_unused)
    # print("Raw shape:", raw.shape)
    # raw = raw.astype(np.float32) - 64
    # raw = np.clip(raw, 0.0, None)
    # raw_copy = raw.copy()
    # corrected = apply_lsc_gain_maps(
    #     lsc_npz_path,
    #     raw,
    #     bit_depth=10,
    #     save_debug=True
    # )
    # plot_lsc_evaluation(raw_copy, corrected, save_folder=f"{input_folder}/lsc_eval")


# lsc接口调用示例：
# from lsc import apply_lsc_gain_maps
# corrected = apply_lsc_gain_maps(lsc_path,raw,bit_depth=10,save_debug=False)

# 参数说明：
# lsc_path: LSC npz文件路径，逐像素矫正，不需要进行差值,位于../config目录下
# raw: 需要矫正的raw图像数据，numpy array格式，去掉了边缘未使用区域且减去了black level
# bit_depth: raw位深，默认10bit
# save_debug: 是否保存应用lsc后的raw文件shape(1593,1194)，默认不保存