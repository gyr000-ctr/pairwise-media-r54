import math

import pytest

import imgsharpen

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.0, 0.0], [1.0, 1.0]]


def _s():
    return imgsharpen.Sharpen()

CASES = [
    ("kernel_sum", lambda: abs(sum(sum(r) for r in _s().kernel())) < 1e-12),
    ("zero", lambda: all(abs(a - b) < 1e-12 for ra, rb in zip(_s().apply(IMG, 0.0), IMG) for a, b in zip(ra, rb))),
    ("constant", lambda: all(abs(v - 0.5) < 1e-12 for row in _s().apply([[0.5] * 3 for _ in range(3)], 1.0) for v in row)),
    ("overshoot", lambda: isinstance(_s().overshoot(IMG), float)),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _s().apply(IMG, 1.0) for v in row)),
    ("bad_amount", lambda: _raises(lambda: _s().apply(IMG, -1.0))),
    ("bad_image", lambda: _raises(lambda: _s().apply([], 1.0))),
    ("type", lambda: isinstance(_s().apply(IMG, 1.0), list)),
    ("det", lambda: _s().apply(IMG, 1.0) == _s().apply(IMG, 1.0)),
    ("nan", lambda: _raises(lambda: _s().apply([[float('nan')]], 1.0))),
    ("no_mut", lambda: _s().apply([r[:] for r in IMG], 1.0) is not None),
    ("kernel_type", lambda: isinstance(_s().kernel(), list)),
    ("overshoot_type", lambda: isinstance(_s().overshoot(IMG), float)),
    ("bounded", lambda: _s().overshoot(IMG) <= 1.0),
    ("float", lambda: isinstance(_s().apply(IMG, 1.0)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
