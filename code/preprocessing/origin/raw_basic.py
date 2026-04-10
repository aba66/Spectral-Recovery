import numpy as np

def read_raw_uint16(path, width, height, header_bytes=0, byteorder='little'):
    # 读取无头 raw，返回 shape=(height, width) 的 numpy.uint16 数组
    # path: 文件路径
    # width,height: 原始尺寸
    # header_bytes: 文件开头需要跳过的字节（默认为0）
    # byteorder: 'little' 或 'big'
    n_pixels = width * height
    dtype = np.dtype(np.uint16)
    # 读取文件
    with open(path, 'rb') as f:
        if header_bytes:
            f.seek(header_bytes)
        data = np.fromfile(f, dtype=dtype, count=n_pixels)
    if data.size != n_pixels:
        raise ValueError(f"文件 {path} 像素数 {data.size} 不匹配期望 {n_pixels}，请检查尺寸或 header_bytes。")
    # 处理字节序
    if (byteorder == 'big' and data.dtype.byteorder != '>') or (byteorder == 'little' and data.dtype.byteorder == '>'):
        data = data.byteswap().newbyteorder()
    # reshape 为 (height, width)
    img = data.reshape((height, width))
    return img

def crop_and_align(img, top_unused=6, right_unused=7):
    # 对输入图像先裁去顶部和右侧未使用区域，然后把剩余区域向下修整为可被3整除
    # img: numpy array shape (H, W)
    H, W = img.shape
    # 裁剪
    y0 = top_unused
    x1 = W - right_unused
    cropped = img[y0: , :x1]  # 从第 top_unused 行开始，到第 x1-1 列结束
    Hc, Wc = cropped.shape
    # 将高宽向下修整为 3 的整数倍（保证可以整齐切分 3x3）
    H3 = (Hc // 3) * 3
    W3 = (Wc // 3) * 3
    if H3 != Hc or W3 != Wc:
        # 如果需要修整，就裁掉右下角多余的行/列
        cropped = cropped[:H3, :W3]
    return cropped

def split_3x3_channels(cropped_img, origin=(0,0)):
    # 将裁剪后（且宽高为3的倍数）的图像按 3x3 mosaic 拆成 9 个通道
    # origin: 指定 mosaic 在 cropped_img 中的起始偏移 (row_offset, col_offset)
    # 返回 channels: list 长度 9，每项为 numpy array，尺寸为 (H/3, W/3)
    roff, coff = origin
    Hc, Wc = cropped_img.shape
    # 检查能否被3整除
    assert Hc % 3 == 0 and Wc % 3 == 0, "输入图像宽高需要为3的倍数"
    ch_h = Hc // 3
    ch_w = Wc // 3
    channels = []
    # 按 (row_mod, col_mod) 枚举 3x3 的位置
    for rmod in range(3):
        for cmod in range(3):
            rstart = (rmod + roff) % 3
            cstart = (cmod + coff) % 3
            # 使用切片步长为3抽取对应子像素
            ch = cropped_img[rstart::3, cstart::3]
            # 有时因为 origin 导致的偏移，size 仍会为 ch_h/ch_w
            channels.append(ch.copy())
    return channels  # channels[0] 对应 (0,0), channels[1] (0,1), ... channels[8] (2,2)