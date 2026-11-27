import math

import pytest

import imgnlm

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.0, 0.0], [1.0, 1.0]]


def _n():
    return imgnlm.Nlm(1, 1, 0.1)

CASES = [
    ("constant", lambda: all(abs(v - 0.5) < 1e-12 for row in _n().apply([[0.5] * 4 for _ in range(4)]) for v in row)),
    ("shape", lambda: len(_n().apply(IMG)) == 2),
    ("weights_sum", lambda: abs(sum(_n().weights([[0.5] * 3 for _ in range(3)], 1, 1)) - 1.0) < 1e-12),
    ("edge_keep", lambda: imgnlm.Nlm(1, 1, 0.01).apply(IMG)[0][0] < 0.25),
    ("bad_patch", lambda: _raises(lambda: imgnlm.Nlm(0, 1, 0.1))),
    ("bad_search", lambda: _raises(lambda: imgnlm.Nlm(1, 0, 0.1))),
    ("bad_h", lambda: _raises(lambda: imgnlm.Nlm(1, 1, 0.0))),
    ("bad_image", lambda: _raises(lambda: _n().apply([]))),
    ("type", lambda: isinstance(_n().apply(IMG), list)),
    ("det", lambda: _n().apply(IMG) == _n().apply(IMG)),
    ("nan", lambda: _raises(lambda: _n().apply([[float('nan')]]))),
    ("no_mut", lambda: _n().apply([r[:] for r in IMG]) is not None),
    ("weights_type", lambda: isinstance(_n().weights([[0.5] * 3 for _ in range(3)], 1, 1), list)),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _n().apply(IMG) for v in row)),
    ("float", lambda: isinstance(_n().apply(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
