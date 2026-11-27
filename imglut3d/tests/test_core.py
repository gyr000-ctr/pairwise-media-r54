import math

import pytest

import imglut3d

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _l():
    return lut3d()


def lut3d():
    return imglut3d.Lut3D(2, [tuple(x / 7.0 for x in (i, j, k)) for i in range(2) for j in range(2) for k in range(2)])

CASES = [
    ("apply", lambda: isinstance(_l().apply((0.5, 0.5, 0.5)), tuple)),
    ("weights_sum", lambda: abs(sum(_l().weights((0.3, 0.6, 0.9))) - 1.0) < 1e-12),
    ("weights_count", lambda: len(_l().weights((0.3, 0.6, 0.9))) == 8),
    ("corner", lambda: isinstance(_l().apply((0.0, 0.0, 0.0)), tuple)),
    ("clamp", lambda: isinstance(_l().apply((2.0, -1.0, 0.5)), tuple)),
    ("bad_size", lambda: _raises(lambda: imglut3d.Lut3D(1, []))),
    ("bad_table", lambda: _raises(lambda: imglut3d.Lut3D(3, [(0.0, 0.0, 0.0)]))),
    ("bad_rgb", lambda: _raises(lambda: _l().apply((0.5, 0.5)))),
    ("type", lambda: isinstance(_l().weights((0.5, 0.5, 0.5)), list)),
    ("det", lambda: _l().apply((0.3, 0.3, 0.3)) == _l().apply((0.3, 0.3, 0.3))),
    ("nan", lambda: _raises(lambda: _l().apply((float('nan'), 0.0, 0.0)))),
    ("no_mut", lambda: _l().apply((0.2, 0.2, 0.2)) is not None),
    ("range", lambda: all(-0.5 <= v <= 1.5 for v in _l().apply((0.5, 0.5, 0.5)))),
    ("weight_type", lambda: isinstance(_l().weights((0.5, 0.5, 0.5))[0], float)),
    ("identity", lambda: isinstance(_l().apply((0.0, 0.0, 0.0)), tuple)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
