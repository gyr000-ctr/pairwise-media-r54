"""imglut3d 核心 API（仅使用 Python 标准库）。

实现 3D LUT 的：

* 三线性插值（:meth:`Lut3D.apply` 默认，及 :meth:`Lut3D.weights`）
* 四面体插值（``apply(rgb, "tetrahedral")``）
* 由输出反查输入的牛顿迭代（:meth:`Lut3D.inverse`，含解析雅可比）

table 为长度 ``size**3`` 的序列，每项是长度 3 的 RGB 三元组，
展平顺序为 i（R 轴）最外、k（B 轴）最内，即线性下标
``((i * size) + j) * size + k``。
"""

import math

__all__ = ["Lut3D"]


def _is_real(v):
    return isinstance(v, (int, float)) and not (
        isinstance(v, bool) or math.isnan(v) or math.isinf(v)
    )


class Lut3D:
    """3D 颜色查找表。"""

    def __init__(self, size, table):
        # --- 尺寸校验：必须是 >= 2 的整数 ---
        if isinstance(size, bool) or not isinstance(size, int):
            raise ValueError("size 必须为整数")
        if size < 2:
            raise ValueError("非法 LUT 尺寸：size 必须 >= 2，收到 %r" % (size,))

        n = size * size * size
        if not isinstance(table, (list, tuple)) or len(table) != n:
            raise ValueError(
                "非法 LUT 表：长度必须为 size**3=%d，实际长度 %d"
                % (n, len(table) if hasattr(table, "__len__") else -1)
            )

        # 展平为一维 float 列表，下标 3*idx + channel
        flat = [0.0] * (3 * n)
        for idx, entry in enumerate(table):
            if not isinstance(entry, (list, tuple)) or len(entry) != 3:
                raise ValueError("table 第 %d 项必须是长度为 3 的 RGB 序列" % idx)
            for c in range(3):
                v = entry[c]
                if not _is_real(v):
                    raise ValueError(
                        "table 第 %d 项含非法数值（必须为有限实数）" % idx
                    )
                flat[3 * idx + c] = float(v)

        self.size = size
        self._n = n
        self._table = flat
        self._scale = float(size - 1)
        self._s3 = 3 * size            # j 方向一步的扁平偏移
        self._s3nn = 3 * size * size   # i 方向一步的扁平偏移

    # ------------------------------------------------------------------
    # 输入校验 / 定位单元格
    # ------------------------------------------------------------------
    def _cell(self, rgb):
        """校验 rgb，clamp 到 [0,1]，返回 (i0,j0,k0,dx,dy,dz)。"""
        if not isinstance(rgb, (list, tuple)) or len(rgb) != 3:
            raise ValueError("rgb 必须是长度为 3 的序列")
        x, y, z = rgb
        if not (_is_real(x) and _is_real(y) and _is_real(z)):
            raise ValueError("rgb 分量必须为有限实数（不允许 NaN/Inf）")
        x = float(x)
        y = float(y)
        z = float(z)
        # 边界 clamp
        if x < 0.0:
            x = 0.0
        elif x > 1.0:
            x = 1.0
        if y < 0.0:
            y = 0.0
        elif y > 1.0:
            y = 1.0
        if z < 0.0:
            z = 0.0
        elif z > 1.0:
            z = 1.0

        scale = self._scale
        fx = x * scale
        fy = y * scale
        fz = z * scale
        n = self.size
        i0 = int(fx)
        j0 = int(fy)
        k0 = int(fz)
        last = n - 1
        if i0 >= last:
            i0, dx = last, 0.0
        else:
            dx = fx - i0
        if j0 >= last:
            j0, dy = last, 0.0
        else:
            dy = fy - j0
        if k0 >= last:
            k0, dz = last, 0.0
        else:
            dz = fz - k0
        return i0, j0, k0, dx, dy, dz

    def _bases(self, i0, j0, k0):
        """返回单元格 8 个角点在扁平表中的起始下标（k 最快）。

        位于上边界（i0/j0/k0 == size-1）时，上角点折叠到最后一个网格点。
        """
        n = self.size
        i1 = min(i0 + 1, n - 1)
        j1 = min(j0 + 1, n - 1)
        k1 = min(k0 + 1, n - 1)
        s3 = self._s3
        s3nn = self._s3nn
        b000 = 3 * ((i0 * n + j0) * n + k0)
        b001 = 3 * ((i0 * n + j0) * n + k1)
        b010 = 3 * ((i0 * n + j1) * n + k0)
        b011 = 3 * ((i0 * n + j1) * n + k1)
        b100 = 3 * ((i1 * n + j0) * n + k0)
        b101 = 3 * ((i1 * n + j0) * n + k1)
        b110 = 3 * ((i1 * n + j1) * n + k0)
        b111 = 3 * ((i1 * n + j1) * n + k1)
        return (b000, b001, b010, b011, b100, b101, b110, b111)

    # ------------------------------------------------------------------
    # 三线性
    # ------------------------------------------------------------------
    def weights(self, rgb):
        """三线性插值的 8 个角点权重（顺序与 table 展平顺序一致）。"""
        _i0, _j0, _k0, dx, dy, dz = self._cell(rgb)
        ox = 1.0 - dx
        oy = 1.0 - dy
        oz = 1.0 - dz
        return [
            ox * oy * oz,  # 000
            ox * oy * dz,  # 001
            ox * dy * oz,  # 010
            ox * dy * dz,  # 011
            dx * oy * oz,  # 100
            dx * oy * dz,  # 101
            dx * dy * oz,  # 110
            dx * dy * dz,  # 111
        ]

    def _trilinear(self, b, dx, dy, dz):
        t = self._table
        ox = 1.0 - dx
        oy = 1.0 - dy
        oz = 1.0 - dz
        b000, b001, b010, b011, b100, b101, b110, b111 = b
        out = [0.0, 0.0, 0.0]
        for c in (0, 1, 2):
            # 沿 x 做 4 次 lerp
            x00 = t[b000 + c] * ox + t[b100 + c] * dx
            x01 = t[b001 + c] * ox + t[b101 + c] * dx
            x10 = t[b010 + c] * ox + t[b110 + c] * dx
            x11 = t[b011 + c] * ox + t[b111 + c] * dx
            # 沿 y
            y0 = x00 * oy + x10 * dy
            y1 = x01 * oy + x11 * dy
            # 沿 z
            out[c] = y0 * oz + y1 * dz
        return (out[0], out[1], out[2])

    # ------------------------------------------------------------------
    # 四面体
    # ------------------------------------------------------------------
    def _tetrahedral(self, b, dx, dy, dz):
        b000, b001, b010, b011, b100, b101, b110, b111 = b
        # 按 dx/dy/dz 的相对大小选择立方体被剖分成的 6 个四面体之一，
        # 每个四面体取 4 个角点，权重均非负且和为 1。
        if dx >= dy:
            if dy >= dz:
                # 000,100,110,111
                q = (b000, b100, b110, b111)
                w = (1.0 - dx, dx - dy, dy - dz, dz)
            elif dx >= dz:
                # 000,100,101,111
                q = (b000, b100, b101, b111)
                w = (1.0 - dx, dx - dz, dz - dy, dy)
            else:
                # 000,001,101,111
                q = (b000, b001, b101, b111)
                w = (1.0 - dz, dz - dx, dx - dy, dy)
        else:
            if dy < dz:
                # 000,001,011,111
                q = (b000, b001, b011, b111)
                w = (1.0 - dz, dz - dy, dy - dx, dx)
            elif dx >= dz:
                # 000,010,110,111
                q = (b000, b010, b110, b111)
                w = (1.0 - dy, dy - dx, dx - dz, dz)
            else:
                # 000,010,011,111
                q = (b000, b010, b011, b111)
                w = (1.0 - dy, dy - dz, dz - dx, dx)

        t = self._table
        q0, q1, q2, q3 = q
        w0, w1, w2, w3 = w
        out = [0.0, 0.0, 0.0]
        for c in (0, 1, 2):
            out[c] = (
                t[q0 + c] * w0
                + t[q1 + c] * w1
                + t[q2 + c] * w2
                + t[q3 + c] * w3
            )
        return (out[0], out[1], out[2])

    # ------------------------------------------------------------------
    # 对外查表
    # ------------------------------------------------------------------
    def apply(self, rgb, method="trilinear"):
        """查 LUT。method 取 ``"trilinear"`` 或 ``"tetrahedral"``。"""
        i0, j0, k0, dx, dy, dz = self._cell(rgb)
        b = self._bases(i0, j0, k0)
        if method == "trilinear":
            return self._trilinear(b, dx, dy, dz)
        if method == "tetrahedral":
            return self._tetrahedral(b, dx, dy, dz)
        raise ValueError("method 必须是 'trilinear' 或 'tetrahedral'")

    # ------------------------------------------------------------------
    # 反查：牛顿迭代（解析雅可比）+ 网格/模式搜索兜底
    # ------------------------------------------------------------------
    def _eval_jac(self, x):
        """三线性插值在 x 处的函数值与解析雅可比（3x3，按列存放）。"""
        i0, j0, k0, dx, dy, dz = self._cell(x)
        b = self._bases(i0, j0, k0)
        t = self._table
        ox = 1.0 - dx
        oy = 1.0 - dy
        oz = 1.0 - dz
        inv_scale = 1.0 / self._scale

        f = [0.0, 0.0, 0.0]
        jx = [0.0, 0.0, 0.0]
        jy = [0.0, 0.0, 0.0]
        jz = [0.0, 0.0, 0.0]
        b000, b001, b010, b011, b100, b101, b110, b111 = b
        for c in (0, 1, 2):
            v000 = t[b000 + c]
            v001 = t[b001 + c]
            v010 = t[b010 + c]
            v011 = t[b011 + c]
            v100 = t[b100 + c]
            v101 = t[b101 + c]
            v110 = t[b110 + c]
            v111 = t[b111 + c]

            x00 = v000 * ox + v100 * dx
            x01 = v001 * ox + v101 * dx
            x10 = v010 * ox + v110 * dx
            x11 = v011 * ox + v111 * dx
            y0 = x00 * oy + x10 * dy
            y1 = x01 * oy + x11 * dy
            f[c] = y0 * oz + y1 * dz

            # 三线性基函数对各轴的偏导（除以网格间距 1/scale）
            jx[c] = (
                oy * oz * (v100 - v000)
                + oy * dz * (v101 - v001)
                + dy * oz * (v110 - v010)
                + dy * dz * (v111 - v011)
            ) * inv_scale
            jy[c] = (
                ox * oz * (v010 - v000)
                + ox * dz * (v011 - v001)
                + dx * oz * (v110 - v100)
                + dx * dz * (v111 - v101)
            ) * inv_scale
            jz[c] = (
                ox * oy * (v001 - v000)
                + ox * dy * (v011 - v010)
                + dx * oy * (v101 - v100)
                + dx * dy * (v111 - v110)
            ) * inv_scale
        return f, (jx, jy, jz)

    @staticmethod
    def _solve3(j, r):
        """解 J delta = r（Cramer 法则），奇异返回 None。"""
        jx, jy, jz = j
        det = (
            jx[0] * (jy[1] * jz[2] - jy[2] * jz[1])
            - jy[0] * (jx[1] * jz[2] - jx[2] * jz[1])
            + jz[0] * (jx[1] * jy[2] - jx[2] * jy[1])
        )
        if abs(det) < 1e-14:
            return None
        d0 = (
            r[0] * (jy[1] * jz[2] - jy[2] * jz[1])
            - jy[0] * (r[1] * jz[2] - r[2] * jz[1])
            + jz[0] * (r[1] * jy[2] - r[2] * jy[1])
        ) / det
        d1 = (
            jx[0] * (r[1] * jz[2] - r[2] * jz[1])
            - r[0] * (jx[1] * jz[2] - jx[2] * jz[1])
            + jz[0] * (jx[1] * r[2] - jx[2] * r[1])
        ) / det
        d2 = (
            jx[0] * (jy[1] * r[2] - jy[2] * r[1])
            - jy[0] * (jx[1] * r[2] - jx[2] * r[1])
            + r[0] * (jx[1] * jy[2] - jx[2] * jy[1])
        ) / det
        return d0, d1, d2

    def _newton(self, x, target, tol, max_iter):
        """从 x 出发做带 clamp 的牛顿迭代，就地更新 x，返回是否收敛。"""
        best = list(x)
        best_res = float("inf")
        for _ in range(max_iter):
            f, j = self._eval_jac(x)
            r = (f[0] - target[0], f[1] - target[1], f[2] - target[2])
            res = abs(r[0]) + abs(r[1]) + abs(r[2])
            if res < best_res:
                best_res = res
                best = list(x)
            if res <= tol:
                return True
            delta = self._solve3(j, r)
            if delta is None:
                break
            dx, dy, dz = delta
            nx = x[0] - dx
            ny = x[1] - dy
            nz = x[2] - dz
            # 迭代点始终 clamp 在定义域内
            if nx < 0.0:
                nx = 0.0
            elif nx > 1.0:
                nx = 1.0
            if ny < 0.0:
                ny = 0.0
            elif ny > 1.0:
                ny = 1.0
            if nz < 0.0:
                nz = 0.0
            elif nz > 1.0:
                nz = 1.0
            if (
                abs(nx - x[0]) < 1e-12
                and abs(ny - x[1]) < 1e-12
                and abs(nz - x[2]) < 1e-12
            ):
                x[0], x[1], x[2] = nx, ny, nz
                f = self.apply(x)
                res = (
                    abs(f[0] - target[0])
                    + abs(f[1] - target[1])
                    + abs(f[2] - target[2])
                )
                if res < best_res:
                    best_res = res
                    best = list(x)
                break
            x[0], x[1], x[2] = nx, ny, nz
        x[0], x[1], x[2] = best
        return best_res <= tol

    def _grid_seed(self, target):
        """粗网格搜索残差最小点，作为牛顿迭代的初值。"""
        best = [0.5, 0.5, 0.5]
        best_res = float("inf")
        m = 8
        for a in range(m):
            x = a / (m - 1)
            for b in range(m):
                y = b / (m - 1)
                for c in range(m):
                    z = c / (m - 1)
                    f = self.apply((x, y, z))
                    res = (
                        (f[0] - target[0]) ** 2
                        + (f[1] - target[1]) ** 2
                        + (f[2] - target[2]) ** 2
                    )
                    if res < best_res:
                        best_res = res
                        best = [x, y, z]
        return best

    def _pattern_search(self, x, target):
        """坐标模式搜索兜底，逐步缩小步长。"""
        def residual(p):
            f = self.apply(p)
            return (
                (f[0] - target[0]) ** 2
                + (f[1] - target[1]) ** 2
                + (f[2] - target[2]) ** 2
            )

        best_res = residual(x)
        step = 0.25
        while step > 1e-9:
            improved = False
            for axis in range(3):
                for sign in (1.0, -1.0):
                    cand = list(x)
                    cand[axis] = cand[axis] + sign * step
                    if cand[axis] < 0.0:
                        cand[axis] = 0.0
                    elif cand[axis] > 1.0:
                        cand[axis] = 1.0
                    res = residual(cand)
                    if res < best_res:
                        best_res = res
                        x = cand
                        improved = True
            if not improved:
                step *= 0.5
        return x, best_res

    def inverse(self, target, tol=1e-10, max_iter=32):
        """由输出 RGB 反查输入 RGB（牛顿迭代，失败时自动兜底）。"""
        if not isinstance(target, (list, tuple)) or len(target) != 3:
            raise ValueError("target 必须是长度为 3 的序列")
        if not all(_is_real(v) for v in target):
            raise ValueError("target 分量必须为有限实数")
        target = (float(target[0]), float(target[1]), float(target[2]))

        x = [0.5, 0.5, 0.5]
        converged = self._newton(x, target, tol, max_iter)
        if not converged:
            x = self._grid_seed(target)
            converged = self._newton(x, target, tol, max_iter)
        if not converged:
            x, _res = self._pattern_search(x, target)
            self._newton(x, target, tol, max_iter)

        f = self.apply(x)
        res = max(
            abs(f[0] - target[0]),
            abs(f[1] - target[1]),
            abs(f[2] - target[2]),
        )
        if res > 1e-7:
            raise ValueError("反查失败：目标输出可能不在 LUT 的值域内")
        return (x[0], x[1], x[2])
