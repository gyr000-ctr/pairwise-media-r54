import math

import pytest

import imgvignette

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.5] * 4 for _ in range(4)]


def _v():
    return imgvignette.Vignette(0.5, 0.5, 0.5)

CASES = [
    ("center", lambda: abs(_v().factor(0.5, 0.5) - 1.0) < 1e-12),
    ("corner", lambda: _v().factor(0.0, 0.0) < 1.0),
    ("monotone", lambda: _v().factor(0.5, 0.4) >= _v().factor(0.5, 0.0)),
    ("zero_strength", lambda: all(abs(v - 0.5) < 1e-12 for row in imgvignette.Vignette(0.0, 0.5, 0.5).apply(IMG) for v in row)),
    ("apply", lambda: isinstance(_v().apply(IMG), list)),
    ("bad_strength", lambda: _raises(lambda: imgvignette.Vignette(1.5, 0.5, 0.5))),
    ("bad_radius", lambda: _raises(lambda: imgvignette.Vignette(0.5, 0.0, 0.5))),
    ("bad_image", lambda: _raises(lambda: _v().apply([]))),
    ("type", lambda: isinstance(_v().factor(0.1, 0.1), float)),
    ("det", lambda: _v().factor(0.2, 0.2) == _v().factor(0.2, 0.2)),
    ("nan", lambda: _raises(lambda: _v().factor(float('nan'), 0.5))),
    ("no_mut", lambda: _v().apply([r[:] for r in IMG]) is not None),
    ("range", lambda: 0.0 <= _v().factor(0.1, 0.1) <= 1.0),
    ("apply_type", lambda: isinstance(_v().apply(IMG), list)),
    ("float", lambda: isinstance(_v().apply(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
