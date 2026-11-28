"""imgnlm 核心 API（非局部均值去噪，仅使用 Python 标准库）。

权重按块相似度（块间平方差之和）做指数衰减：``w = exp(-d / h**2)``，
归一化后权重和为 1。搜索窗 ``search`` 与块尺寸 ``patch`` 均可配置，
边界使用边缘复制（clamp）处理。

实现要点：
- 块距离用水平 + 垂直滑窗（box filter）增量计算，复杂度与块尺寸解耦，
  垂直窗口用长度 k 的环形缓冲与水平计算融合，cache 友好且额外内存仅 k 行；
- 零位移 (0,0) 的块距离恒为 0、权重恒为 1，直接初值化，省去一次完整计算；
- 行级中间缓冲在各位移间复用，减少分配与 GC；
- 大图按行带通过 ``multiprocessing``（fork、写时复制）并行，
  输出整形与值域钳制也在工作进程内完成；小图走纯串行路径。
"""

import math
import multiprocessing
import os

__all__ = [
    "Nlm",
    "PatchSizeError",
    "SearchWindowError",
    "FilterStrengthError",
    "ImageError",
]


class PatchSizeError(ValueError):
    """非法块尺寸 patch。"""


class SearchWindowError(ValueError):
    """非法搜索窗半径 search。"""


class FilterStrengthError(ValueError):
    """非法滤波强度 h。"""


class ImageError(ValueError):
    """非法输入图像。"""


def _is_positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _check_image(image):
    """校验图像并返回 (高, 宽, 最小值, 最大值)。"""
    if not isinstance(image, list) or not image:
        raise ImageError("image must be a non-empty list of rows")
    width = None
    lo = math.inf
    hi = -math.inf
    for row in image:
        if not isinstance(row, list) or not row:
            raise ImageError("each image row must be a non-empty list")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ImageError("image rows must all have the same length")
        for value in row:
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ImageError("pixel values must be real numbers")
            if not math.isfinite(value):
                raise ImageError("pixel values must be finite (no NaN/inf)")
            if value < lo:
                lo = value
            if value > hi:
                hi = value
    return len(image), width, float(lo), float(hi)


def _pad_image(image, height, width, margin):
    """以边缘复制方式填充，返回一维扁平数组与 (ph, pw)。"""
    ph = height + 2 * margin
    pw = width + 2 * margin
    pad = [0.0] * (ph * pw)
    for r in range(height):
        base = (r + margin) * pw + margin
        row = image[r]
        for c in range(width):
            pad[base + c] = row[c]
    # 左右复制
    for pr in range(ph):
        b = pr * pw
        left = pad[b + margin]
        right = pad[b + pw - margin - 1]
        for pc in range(margin):
            pad[b + pc] = left
            pad[b + pw - 1 - pc] = right
    # 上下复制
    last_top = (ph - margin - 1) * pw
    for pc in range(pw):
        top = pad[margin * pw + pc]
        bottom = pad[last_top + pc]
        for pr in range(margin):
            pad[pr * pw + pc] = top
            pad[(ph - 1 - pr) * pw + pc] = bottom
    return pad, ph, pw


def _denoise_rows(pad, pw, width, r0, r1, patch_r, search_r, h2):
    """对原图像行 [r0, r1) 做 NLM，返回一维浮点结果。

    块距离通过水平 + 垂直滑窗增量计算，并把垂直窗口用长度 k 的环形缓冲
    与水平行计算融合（cache 友好、额外内存仅 k 行）。零位移 (0,0) 的
    距离恒为 0、权重恒为 1，作为累加初值。
    """
    k = 2 * patch_r + 1
    band_h = r1 - r0
    n = band_h * width
    margin = patch_r + search_r
    # (0,0) 候选：权重 1，像素值即中心像素
    wsum = [1.0] * n
    wval = [0.0] * n
    center_base = (margin + r0) * pw + margin
    for r in range(band_h):
        cb = center_base + r * pw
        ob = r * width
        for c in range(width):
            wval[ob + c] = pad[cb + c]
    exp_ = math.exp
    nrows = band_h + 2 * patch_r
    last_col = search_r + 2 * patch_r
    ring = [[0.0] * width for _ in range(k)]
    vrun = [0.0] * width
    for dr in range(-search_r, search_r + 1):
        for dc in range(-search_r, search_r + 1):
            if dr == 0 and dc == 0:
                continue
            shift = dr * pw + dc
            # 预填前 k 个水平行，同时建立垂直窗口和 vrun
            for c in range(width):
                vrun[c] = 0.0
            for rr in range(k):
                base = (search_r + r0 + rr) * pw
                s = 0.0
                q0 = base + search_r
                for t in range(k):
                    df = pad[q0 + t] - pad[q0 + t + shift]
                    s += df * df
                hrow = ring[rr]
                hrow[0] = s
                vrun[0] += s
                for c in range(1, width):
                    qo = base + search_r + c - 1
                    qn = base + last_col + c
                    dfo = pad[qo] - pad[qo + shift]
                    dfn = pad[qn] - pad[qn + shift]
                    s += dfn * dfn - dfo * dfo
                    hrow[c] = s
                    vrun[c] += s
            # 输出第 0 行
            jb = (margin + r0 + dr) * pw + (margin + dc)
            for c in range(width):
                w = exp_(-vrun[c] / h2)
                wsum[c] += w
                wval[c] += w * pad[jb + c]
            # 其余行：环形缓冲滑窗，新旧行差量更新 vrun
            for rr in range(k, nrows):
                slot = rr % k
                hrow = ring[slot]
                base = (search_r + r0 + rr) * pw
                s = 0.0
                q0 = base + search_r
                for t in range(k):
                    df = pad[q0 + t] - pad[q0 + t + shift]
                    s += df * df
                old0 = hrow[0]
                hrow[0] = s
                vrun[0] += s - old0
                for c in range(1, width):
                    qo = base + search_r + c - 1
                    qn = base + last_col + c
                    dfo = pad[qo] - pad[qo + shift]
                    dfn = pad[qn] - pad[qn + shift]
                    s += dfn * dfn - dfo * dfo
                    old = hrow[c]
                    hrow[c] = s
                    vrun[c] += s - old
                r_out = rr - k + 1
                ob = r_out * width
                jb2 = (margin + r0 + r_out + dr) * pw + (margin + dc)
                for c in range(width):
                    w = exp_(-vrun[c] / h2)
                    p = ob + c
                    wsum[p] += w
                    wval[p] += w * pad[jb2 + c]
    return [wval[p] / wsum[p] for p in range(n)]


def _reshape_clamp(flat, width, band_h, lo, hi):
    rows = []
    idx = 0
    for _ in range(band_h):
        row = [0.0] * width
        for c in range(width):
            v = flat[idx]
            idx += 1
            if v < lo:
                v = lo
            elif v > hi:
                v = hi
            row[c] = v
        rows.append(row)
    return rows


# fork 出来的工作进程通过写时复制继承该全局，避免逐任务 pickle 大图
_WORK = {}


def _band_worker(task):
    (pw, width, r0, r1, patch_r, search_r, h2, lo, hi) = task
    flat = _denoise_rows(
        _WORK["pad"], pw, width, r0, r1, patch_r, search_r, h2
    )
    return r0, _reshape_clamp(flat, width, r1 - r0, lo, hi)


class Nlm:
    """非局部均值去噪器。

    参数:
        patch: 块边长（正整数，半径 ``R = patch // 2``）。
        search: 搜索窗边长（正整数，半径 ``S = search // 2``）。
        h: 滤波强度（正实数），越大平滑越强。
    """

    _PARALLEL_PIXELS = 100_000

    def __init__(self, patch, search, h):
        if not _is_positive_int(patch):
            raise PatchSizeError(
                "invalid patch size %r: expected positive int" % (patch,)
            )
        if not _is_positive_int(search):
            raise SearchWindowError(
                "invalid search window %r: expected positive int" % (search,)
            )
        if (
            not isinstance(h, (int, float))
            or isinstance(h, bool)
            or not math.isfinite(h)
            or h <= 0
        ):
            raise FilterStrengthError(
                "invalid filter strength h=%r: expected positive finite number" % (h,)
            )
        self._patch = patch
        self._search = search
        self._patch_r = patch // 2
        self._search_r = search // 2
        self._h = float(h)
        self._h2 = self._h * self._h

    def weights(self, image, x, y):
        """返回像素 (x, y) 在搜索窗内各候选位置的归一化权重（扁平 list）。"""
        height, width, _, _ = _check_image(image)
        if not (isinstance(x, int) and isinstance(y, int)
                and not isinstance(x, bool) and not isinstance(y, bool)
                and 0 <= x < width and 0 <= y < height):
            raise ImageError("(x, y) out of image bounds")
        r = self._patch_r
        s = self._search_r
        margin = r + s
        pad, _, pw = _pad_image(image, height, width, margin)
        i0 = (y + margin) * pw + (x + margin)
        offsets = [
            dr * pw + dc
            for dr in range(-r, r + 1)
            for dc in range(-r, r + 1)
        ]
        exp_ = math.exp
        h2 = self._h2
        raw = []
        for dr in range(-s, s + 1):
            for dc in range(-s, s + 1):
                j0 = i0 + dr * pw + dc
                dist = 0.0
                for off in offsets:
                    df = pad[i0 + off] - pad[j0 + off]
                    dist += df * df
                raw.append(exp_(-dist / h2))
        total = sum(raw)
        return [w / total for w in raw]

    def apply(self, image):
        """对整幅图去噪，返回与输入同形状的 list[list[float]]。"""
        height, width, lo, hi = _check_image(image)
        r = self._patch_r
        s = self._search_r
        margin = r + s
        pad, _, pw = _pad_image(image, height, width, margin)
        total_pixels = height * width

        out = None
        if total_pixels >= self._PARALLEL_PIXELS and "fork" in (
            multiprocessing.get_all_start_methods()
        ):
            workers = min(os.cpu_count() or 1, height)
            if workers >= 2:
                step = (height + workers - 1) // workers
                tasks = [
                    (pw, width, r0, min(height, r0 + step), r, s,
                     self._h2, lo, hi)
                    for r0 in range(0, height, step)
                ]
                try:
                    _WORK["pad"] = pad
                    ctx = multiprocessing.get_context("fork")
                    with ctx.Pool(min(workers, len(tasks))) as pool:
                        parts = pool.map(_band_worker, tasks)
                    out = [None] * height
                    for r0, rows in parts:
                        for i, row in enumerate(rows):
                            out[r0 + i] = row
                except Exception:
                    out = None  # 并行失败时回退串行
        if out is None:
            flat = _denoise_rows(
                pad, pw, width, 0, height, r, s, self._h2
            )
            out = _reshape_clamp(flat, width, height, lo, hi)
        return out
