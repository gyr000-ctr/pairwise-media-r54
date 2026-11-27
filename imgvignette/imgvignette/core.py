"""imgvignette 核心 —— 物理暗角（cos^4）与解析积分（仅标准库）。

模型
----
图像坐标归一化到 [0, 1] x [0, 1]，光心为 (0.5, 0.5)。对给定画幅
（椭圆或圆角矩形）定义归一化径向坐标 ``rho``：光心处为 0，画幅边界
上为 1，边界外大于 1。

透镜照度服从 cos^4 定律：视场角 ``theta`` 处的照度为
``E0 * cos(theta)**4``。取单位焦距 ``tan(theta) = rho``，则
``cos(theta) = 1 / sqrt(1 + rho**2)``，物理衰减为
``g(rho) = (1 + rho**2) ** -2``。``softness`` 将指数由 cos^4 的 2
连续插值到 cos^2 的 1：``g(rho) = (1 + rho**2) ** -(2 - softness)``。

最终衰减因子为 ``1 - strength * (1 - g(rho))``：强度 0 时恒等，
光心处恰为 1，并随 rho 单调递减。
"""

import math

__all__ = [
    "Vignette",
    "VignetteError",
    "InvalidStrengthError",
    "InvalidFrameError",
    "InvalidImageError",
]

_TABLE_SIZE = 8192          # apply() 查找表分段数
_GL_ORDER = 64              # 解析积分用的 Gauss-Legendre 点数
_POLY_START = 32            # 多项式拟合初始项数
_POLY_MAX = 512             # 多项式拟合最大项数
_POLY_TOL = 1e-9            # 拟合收敛判据（尾部系数）


class VignetteError(ValueError):
    """imgvignette 错误基类（本身是 ValueError）。"""


class InvalidStrengthError(VignetteError):
    """strength 不是 [0, 1] 内的有限实数。"""


class InvalidFrameError(VignetteError):
    """画幅几何参数（radius / softness / shape / aspect / corner）非法。"""


class InvalidImageError(VignetteError):
    """apply() 收到非法图像。"""


def _is_real(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _gauss_legendre(order):
    """[-1, 1] 上的 Gauss-Legendre 节点与权重（Newton 迭代求根）。"""
    n = order
    nodes = [0.0] * n
    weights = [0.0] * n
    m = (n + 1) // 2
    for i in range(m):
        z = math.cos(math.pi * (i + 0.75) / (n + 0.5))
        while True:
            p1, p2 = 1.0, 0.0
            for j in range(1, n + 1):
                p1, p2 = ((2.0 * j - 1.0) * z * p1 - (j - 1.0) * p2) / j, p1
            pp = n * (z * p1 - p2) / (z * z - 1.0)
            z1 = z
            z = z1 - p1 / pp
            if abs(z - z1) < 1e-15:
                break
        nodes[i] = -z
        nodes[n - 1 - i] = z
        weights[i] = weights[n - 1 - i] = 2.0 / ((1.0 - z * z) * pp * pp)
    return nodes, weights


_GL_NODES, _GL_WEIGHTS = _gauss_legendre(_GL_ORDER)
_GL2_NODES, _GL2_WEIGHTS = _gauss_legendre(2 * _GL_ORDER)


class Vignette:
    """物理 cos^4 暗角。

    参数：
        strength: 强度，[0, 1]；0 为恒等。
        radius:   画幅基准半径（归一化坐标），(0, 1]。
        softness: 柔和度，[0, 1]；0 为严格 cos^4，1 退化为 cos^2。
        shape:    "ellipse" 或 "rounded_rect"。
        aspect:   纵向与横向半径之比，(0, 16]。
        corner:   圆角矩形的圆角占比，[0, 1)。
    """

    SHAPES = ("ellipse", "rounded_rect")

    def __init__(self, strength, radius, softness,
                 shape="ellipse", aspect=1.0, corner=0.25):
        if not _is_real(strength):
            raise InvalidStrengthError(
                "strength 必须是实数，得到 %r" % (strength,))
        strength = float(strength)
        if not math.isfinite(strength) or not 0.0 <= strength <= 1.0:
            raise InvalidStrengthError(
                "strength 必须在 [0, 1] 内，得到 %r" % (strength,))

        if not _is_real(radius) or not math.isfinite(float(radius)) \
                or not 0.0 < float(radius) <= 1.0:
            raise InvalidFrameError(
                "radius 必须在 (0, 1] 内，得到 %r" % (radius,))
        if not _is_real(softness) or not math.isfinite(float(softness)) \
                or not 0.0 <= float(softness) <= 1.0:
            raise InvalidFrameError(
                "softness 必须在 [0, 1] 内，得到 %r" % (softness,))
        if not _is_real(aspect) or not math.isfinite(float(aspect)) \
                or not 0.0 < float(aspect) <= 16.0:
            raise InvalidFrameError(
                "aspect 必须在 (0, 16] 内，得到 %r" % (aspect,))
        if not _is_real(corner) or not math.isfinite(float(corner)) \
                or not 0.0 <= float(corner) < 1.0:
            raise InvalidFrameError(
                "corner 必须在 [0, 1) 内，得到 %r" % (corner,))
        if shape not in self.SHAPES:
            raise InvalidFrameError(
                "shape 必须是 %r 之一，得到 %r" % (self.SHAPES, shape))

        self._s = strength
        self._p = 2.0 - float(softness)
        self._shape = shape
        self._rx = float(radius)
        self._ry = float(radius) * float(aspect)
        self._rc = float(corner) * min(self._rx, self._ry)
        self._m = min(self._rx, self._ry)
        self._rho_max = max(
            self._rho(0.0, 0.0), self._rho(1.0, 0.0),
            self._rho(0.0, 1.0), self._rho(1.0, 1.0),
        )
        self._table, self._tscale = self._build_table()
        self._poly = self._fit_poly()

    # ------------------------------------------------------------------
    # 几何与物理模型
    # ------------------------------------------------------------------

    def _rho(self, x, y):
        """归一化径向坐标：光心 0，画幅边界 1。"""
        if self._shape == "ellipse":
            dx = (x - 0.5) / self._rx
            dy = (y - 0.5) / self._ry
            return math.hypot(dx, dy)
        # 圆角矩形：基于符号距离场，rho = 1 + sdf / min(hx, hy)
        rc = self._rc
        qx = abs(x - 0.5) - (self._rx - rc)
        qy = abs(y - 0.5) - (self._ry - rc)
        if qx > 0.0:
            sdf = (math.hypot(qx, qy) if qy > 0.0 else qx) - rc
        elif qy > 0.0:
            sdf = qy - rc
        else:
            sdf = (qx if qx >= qy else qy) - rc
        rho = 1.0 + sdf / self._m
        return rho if rho > 0.0 else 0.0

    def _g(self, rho):
        """物理衰减 g(rho) = (1 + rho^2) ** -(2 - softness)。"""
        return (1.0 + rho * rho) ** (-self._p)

    def _factor_of_rho(self, rho):
        return 1.0 - self._s * (1.0 - self._g(rho))

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def factor(self, x, y):
        """(x, y) 处的衰减因子，归一化坐标，返回 [0, 1] 的 float。"""
        if not _is_real(x) or not math.isfinite(float(x)):
            raise ValueError("x 必须是有限实数，得到 %r" % (x,))
        if not _is_real(y) or not math.isfinite(float(y)):
            raise ValueError("y 必须是有限实数，得到 %r" % (y,))
        return float(self._factor_of_rho(self._rho(float(x), float(y))))

    def apply(self, image):
        """对像素值嵌套列表（行主序）应用暗角，返回新列表，不改输入。"""
        rows = self._validate_image(image)
        h = len(rows)
        w = len(rows[0])
        if self._s == 0.0:
            return [[float(v) for v in row] for row in rows]
        tab = self._table
        scale = self._tscale
        n = _TABLE_SIZE
        out = []
        if self._shape == "ellipse":
            rx = self._rx
            ry = self._ry
            cols = [(((i + 0.5) / w - 0.5) / rx) ** 2 for i in range(w)]
            for j in range(h):
                yt = (((j + 0.5) / h - 0.5) / ry) ** 2
                orow = []
                append = orow.append
                for v, xt in zip(rows[j], cols):
                    t = (xt + yt) * scale
                    k = int(t)
                    if k >= n:
                        append(v * tab[n])
                    else:
                        append(v * (tab[k] + (tab[k + 1] - tab[k]) * (t - k)))
                out.append(orow)
        else:
            rc = self._rc
            m = self._m
            ax = self._rx - rc
            ay = self._ry - rc
            hypot = math.hypot
            xs = [(i + 0.5) / w - 0.5 for i in range(w)]
            for j in range(h):
                y = (j + 0.5) / h - 0.5
                orow = []
                append = orow.append
                for v, x in zip(rows[j], xs):
                    qx = (x if x >= 0.0 else -x) - ax
                    qy = (y if y >= 0.0 else -y) - ay
                    if qx > 0.0:
                        sdf = (hypot(qx, qy) if qy > 0.0 else qx) - rc
                    elif qy > 0.0:
                        sdf = qy - rc
                    else:
                        sdf = (qx if qx >= qy else qy) - rc
                    rho = 1.0 + sdf / m
                    if rho < 0.0:
                        rho = 0.0
                    t = rho * scale
                    k = int(t)
                    if k >= n:
                        append(v * tab[n])
                    else:
                        append(v * (tab[k] + (tab[k + 1] - tab[k]) * (t - k)))
                out.append(orow)
        return out

    # ------------------------------------------------------------------
    # 多项式拟合对照
    # ------------------------------------------------------------------

    def _fit_poly(self):
        """对 factor(rho) 在 [0, rho_max] 上做 Chebyshev 插值（自适应项数）。"""
        rmax = self._rho_max
        f = self._factor_of_rho
        cos = math.cos
        n = _POLY_START
        while True:
            vals = [f(0.5 * rmax * (cos(math.pi * (j + 0.5) / n) + 1.0))
                    for j in range(n)]
            coeffs = []
            for k in range(n):
                kj = k * math.pi / n
                acc = 0.0
                for j in range(n):
                    acc += vals[j] * cos(kj * (j + 0.5))
                coeffs.append(2.0 * acc / n)
            coeffs[0] *= 0.5
            if max(abs(coeffs[-1]), abs(coeffs[-2])) < _POLY_TOL \
                    or n >= _POLY_MAX:
                return coeffs
            n *= 2

    def _poly_eval(self, rho):
        """Clenshaw 递推求 Chebyshev 级数值。"""
        t = 2.0 * rho / self._rho_max - 1.0
        c = self._poly
        b1 = 0.0
        b2 = 0.0
        for k in range(len(c) - 1, 0, -1):
            b1, b2 = 2.0 * t * b1 - b2 + c[k], b1
        return t * b1 - b2 + c[0]

    def poly_factor(self, x, y):
        """多项式拟合给出的衰减因子（与物理式对照用）。"""
        if not _is_real(x) or not math.isfinite(float(x)):
            raise ValueError("x 必须是有限实数，得到 %r" % (x,))
        if not _is_real(y) or not math.isfinite(float(y)):
            raise ValueError("y 必须是有限实数，得到 %r" % (y,))
        return float(self._poly_eval(self._rho(float(x), float(y))))

    def max_poly_deviation(self, samples=2048):
        """物理式与多项式拟合在 [0, rho_max] 上的最大偏差。"""
        rmax = self._rho_max
        worst = 0.0
        for i in range(samples + 1):
            r = rmax * i / samples
            d = abs(self._poly_eval(r) - self._factor_of_rho(r))
            if d > worst:
                worst = d
        return worst

    # ------------------------------------------------------------------
    # 解析积分
    # ------------------------------------------------------------------

    def analytic_mean(self):
        """整图（单位正方形 [0,1]²）衰减因子的面积均值（解析积分）。

        对 g(rho) 在整图上做高斯积分：椭圆画幅的被积函数处处光滑，
        圆角矩形画幅沿画幅边界与 SDF 分片线连续分片光滑，128x128
        Gauss-Legendre 求积的误差远低于 1e-6。
        """
        acc = 0.0
        for j, wy in enumerate(_GL2_WEIGHTS):
            y = 0.5 * (_GL2_NODES[j] + 1.0)
            inner = 0.0
            for i, wx in enumerate(_GL2_WEIGHTS):
                x = 0.5 * (_GL2_NODES[i] + 1.0)
                inner += wx * self._g(self._rho(x, y))
            acc += wy * inner
        mean_g = 0.25 * acc
        return 1.0 - self._s * (1.0 - mean_g)

    def analytic_frame_mean(self):
        """画幅区域（rho <= 1）内衰减因子的面积均值（解析积分）。

        椭圆：mean_g = ∫₀¹ 2ρ(1+ρ²)^(-p) dρ = (2^(1-p) - 1) / (1 - p)
        （p = 1 时退化为 ln 2），闭式解。
        圆角矩形：按到边界距离 d 把面积元写为 w(d) dd（w 为腐蚀周长，
        闭式），化为一维积分后用 Gauss-Legendre 求值。
        """
        if self._shape == "ellipse":
            q = 1.0 - self._p
            if abs(q) < 1e-12:
                mean_g = math.log(2.0)
            else:
                mean_g = (2.0 ** q - 1.0) / q
        else:
            mean_g = self._rect_mean_g()
        return 1.0 - self._s * (1.0 - mean_g)

    def _rect_mean_g(self):
        hx = self._rx
        hy = self._ry
        rc = self._rc
        m = self._m
        c4 = 4.0 - math.pi
        area = 4.0 * hx * hy - c4 * rc * rc

        def w(d):
            # -dA/dd：圆角矩形腐蚀 d 后的周长
            base = 4.0 * (hx + hy - 2.0 * d)
            if d < rc:
                base -= 2.0 * c4 * (rc - d)
            return base

        def segment(a, b):
            if b <= a:
                return 0.0
            mid = 0.5 * (a + b)
            half = 0.5 * (b - a)
            acc = 0.0
            for node, wt in zip(_GL_NODES, _GL_WEIGHTS):
                d = mid + half * node
                acc += wt * self._g(1.0 - d / m) * w(d)
            return acc * half

        return (segment(0.0, rc) + segment(rc, m)) / area

    def mean_factor(self, width, height):
        """width x height 像素网格上整图衰减因子的面积均值。

        与 analytic_mean() 对照：像素采样均值应接近解析积分。
        """
        if not isinstance(width, int) or isinstance(width, bool) or width < 1:
            raise ValueError("width 必须是正整数，得到 %r" % (width,))
        if not isinstance(height, int) or isinstance(height, bool) or height < 1:
            raise ValueError("height 必须是正整数，得到 %r" % (height,))
        total = 0.0
        for j in range(height):
            y = (j + 0.5) / height
            for i in range(width):
                x = (i + 0.5) / width
                total += self._factor_of_rho(self._rho(x, y))
        return total / (width * height)

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------

    def _build_table(self):
        """apply() 用的查找表：椭圆按 u = rho^2 索引，圆角矩形按 rho。"""
        n = _TABLE_SIZE
        if self._shape == "ellipse":
            cmax = self._rho_max * self._rho_max
            tab = [self._factor_of_rho(math.sqrt(cmax * k / n))
                   for k in range(n + 1)]
        else:
            cmax = self._rho_max
            tab = [self._factor_of_rho(cmax * k / n) for k in range(n + 1)]
        return tab, n / cmax

    @staticmethod
    def _validate_image(image):
        if isinstance(image, (str, bytes)) or not hasattr(image, "__iter__"):
            raise InvalidImageError("image 必须是行的可迭代对象")
        rows = []
        width = None
        for row in image:
            if isinstance(row, (str, bytes)) or not hasattr(row, "__iter__"):
                raise InvalidImageError("image 的每一行必须是可迭代对象")
            r = list(row)
            if not r:
                raise InvalidImageError("image 的行不能为空")
            if width is None:
                width = len(r)
            elif len(r) != width:
                raise InvalidImageError("image 的各行长度必须一致")
            if not all(map(_is_real, r)):
                raise InvalidImageError("image 的像素必须是实数")
            rows.append(r)
        if not rows:
            raise InvalidImageError("image 不能为空")
        return rows
