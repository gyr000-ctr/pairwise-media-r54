import math
import time

import pytest

import imgvignette


def test_cos4_physical_law():
    # softness=0 时必须严格等于 1 - s*(1 - cos^4(atan(rho)))
    v = imgvignette.Vignette(0.7, 0.5, 0.0)
    for i in range(11):
        for j in range(11):
            x, y = i / 10.0, j / 10.0
            rho = math.hypot((x - 0.5) / 0.5, (y - 0.5) / 0.5)
            expect = 1.0 - 0.7 * (1.0 - math.cos(math.atan(rho)) ** 4)
            assert abs(v.factor(x, y) - expect) < 1e-12


def test_polynomial_fit_close():
    # 物理式与多项式拟合对照 <= 1e-6（两种画幅、多组参数）
    for shape in ("ellipse", "rounded_rect"):
        for strength, radius, softness in (
            (0.5, 0.5, 0.5),
            (1.0, 0.3, 0.0),
            (0.8, 0.9, 1.0),
            (0.3, 0.1, 0.2),
        ):
            v = imgvignette.Vignette(strength, radius, softness, shape=shape)
            assert v.max_poly_deviation() <= 1e-6


def test_center_exact_and_monotone():
    for shape in ("ellipse", "rounded_rect"):
        v = imgvignette.Vignette(0.9, 0.5, 0.4, shape=shape)
        assert abs(v.factor(0.5, 0.5) - 1.0) <= 1e-12
        prev = 1.0
        for k in range(1, 51):
            # 沿对角线远离光心，单调递减
            f = v.factor(0.5 + 0.01 * k, 0.5 + 0.01 * k)
            assert f <= prev + 1e-15
            prev = f


def test_analytic_mean_matches_area_mean():
    # 整图衰减因子的面积均值与解析积分差 <= 1%（含画幅超出画面的情形）
    for shape in ("ellipse", "rounded_rect"):
        for radius in (0.45, 0.6):
            v = imgvignette.Vignette(0.8, radius, 0.3, shape=shape, corner=0.3)
            sampled = v.mean_factor(400, 400)
            analytic = v.analytic_mean()
            assert abs(sampled - analytic) / analytic <= 0.01


def test_frame_mean_closed_form():
    # 画幅区域均值：椭圆闭式解 / 圆角矩形一维解析化积分，对照像素采样
    for shape in ("ellipse", "rounded_rect"):
        v = imgvignette.Vignette(0.8, 0.45, 0.3, shape=shape, corner=0.3)
        total = 0.0
        count = 0
        for j in range(400):
            y = (j + 0.5) / 400
            for i in range(400):
                x = (i + 0.5) / 400
                if v._rho(x, y) <= 1.0:
                    total += v.factor(x, y)
                    count += 1
        sampled = total / count
        analytic = v.analytic_frame_mean()
        assert abs(sampled - analytic) / analytic <= 0.01


def test_zero_strength_identity():
    img = [[0.25, 0.5], [0.75, 1.0]]
    out = imgvignette.Vignette(0.0, 0.5, 0.5, shape="rounded_rect").apply(img)
    assert out == [[float(v) for v in row] for row in img]


def test_distinguishable_errors():
    with pytest.raises(imgvignette.InvalidStrengthError):
        imgvignette.Vignette(1.5, 0.5, 0.5)
    with pytest.raises(imgvignette.InvalidStrengthError):
        imgvignette.Vignette(float("nan"), 0.5, 0.5)
    with pytest.raises(imgvignette.InvalidFrameError):
        imgvignette.Vignette(0.5, 0.0, 0.5)
    with pytest.raises(imgvignette.InvalidFrameError):
        imgvignette.Vignette(0.5, 0.5, 0.5, shape="star")
    # 两类错误可区分，且都是 ValueError
    assert issubclass(imgvignette.InvalidStrengthError, ValueError)
    assert issubclass(imgvignette.InvalidFrameError, ValueError)
    assert not issubclass(imgvignette.InvalidStrengthError,
                         imgvignette.InvalidFrameError)
    assert not issubclass(imgvignette.InvalidFrameError,
                          imgvignette.InvalidStrengthError)


def test_perf_megapixel():
    img = [[0.5] * 1000 for _ in range(1000)]
    for shape in ("ellipse", "rounded_rect"):
        v = imgvignette.Vignette(0.6, 0.6, 0.4, shape=shape)
        t0 = time.perf_counter()
        out = v.apply(img)
        dt = time.perf_counter() - t0
        assert len(out) == 1000 and len(out[0]) == 1000
        assert dt < 0.6, "%s apply 耗时 %.3fs" % (shape, dt)
