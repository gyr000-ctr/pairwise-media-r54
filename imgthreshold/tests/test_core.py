import math

import pytest

import imgthreshold

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.0, 0.0], [1.0, 1.0]]


def _t():
    return imgthreshold.Threshold()

CASES = [
    ("otsu", lambda: isinstance(_t().otsu(IMG), float)),
    ("otsu_mid", lambda: abs(_t().otsu(IMG) - 0.5) <= 0.01),
    ("multi", lambda: len(_t().multi([[0.0, 0.3], [0.6, 0.9]], 2)) == 2),
    ("multi_sorted", lambda: all(a <= b for a, b in zip(_t().multi([[0.0, 0.3], [0.6, 0.9]], 2), _t().multi([[0.0, 0.3], [0.6, 0.9]], 2)[1:]))),
    ("between", lambda: isinstance(_t().between_class([0.5] * 256, 128), float)),
    ("constant", lambda: isinstance(_t().otsu([[0.5] * 4 for _ in range(4)]), float)),
    ("bad_levels", lambda: _raises(lambda: _t().multi(IMG, 0))),
    ("bad_image", lambda: _raises(lambda: _t().otsu([]))),
    ("bad_hist", lambda: _raises(lambda: _t().between_class([], 0))),
    ("type", lambda: isinstance(_t().multi([[0.0, 0.3], [0.6, 0.9]], 2), list)),
    ("det", lambda: _t().otsu(IMG) == _t().otsu(IMG)),
    ("nan", lambda: _raises(lambda: _t().otsu([[float('nan')]]))),
    ("no_mut", lambda: _t().otsu([r[:] for r in IMG]) is not None),
    ("float_range", lambda: 0.0 <= _t().otsu(IMG) <= 1.0),
    ("multi_type", lambda: isinstance(_t().multi([[0.0, 0.3], [0.6, 0.9]], 2)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
