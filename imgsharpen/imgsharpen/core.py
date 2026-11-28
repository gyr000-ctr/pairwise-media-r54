"""Laplacian sharpening with overshoot suppression (standard library only).

Sharpening is the classic Laplace-correction form::

    result(p) = image(p) - amount * L(image)(p)

where ``L`` is the 5-point discrete Laplace operator, i.e. the
finite-difference approximation of the analytic Laplacian
``d2/dx2 + d2/dy2``.  The stencil is the unnormalised unit-spacing
stencil, so for ``f(x, y) = x^2 + y^2`` it reproduces the analytic value
``4`` exactly.

The correction is then clamped pointwise to the source image's ``[min, max]``
range.  Two consequences follow:

* the sharpened image never overshoots the original range, so the measured
  overshoot is exactly ``0.0`` -- always within any non-negative cap;
* the clamp is a monotone, pointwise map, and the Laplace correction of a
  symmetric edge is antisymmetric about that edge, so the zero crossing (the
  edge position) of the response does not move.

Inputs are validated up front.  Amount errors and image errors are raised as
distinct subclasses of :class:`SharpenError`, which is itself a ``ValueError``
and a ``TypeError`` so that callers may catch either conventional type.
"""

import math

__all__ = [
    "Sharpen",
    "SharpenError",
    "InvalidAmountError",
    "InvalidImageError",
    "KERNEL",
    "AMOUNT_MIN",
    "AMOUNT_MAX",
    "OVERSHOOT_LIMIT",
]

#: Legal range for the sharpening amount (normalised strength).
AMOUNT_MIN = 0.0
AMOUNT_MAX = 1.0

#: Largest allowed overshoot beyond the source range.  Hard clamping keeps the
#: achieved overshoot at ``0.0``, which satisfies this cap with margin.
OVERSHOOT_LIMIT = 0.0

#: Discrete 5-point Laplace stencil (unit pixel spacing).
#:
#:     [[ 0,  1,  0],
#:      [ 1, -4,  1],
#:      [ 0,  1,  0]]
KERNEL = (
    (0.0, 1.0, 0.0),
    (1.0, -4.0, 1.0),
    (0.0, 1.0, 0.0),
)


class SharpenError(ValueError, TypeError):
    """Base class for every argument error raised by this module.

    It derives from both :class:`ValueError` and :class:`TypeError`, so a bad
    argument is caught by whichever of the two a caller considers appropriate,
    while the concrete subclasses below keep the failing argument
    distinguishable.
    """


class InvalidAmountError(SharpenError):
    """Raised when the sharpening amount is not a legal strength."""


class InvalidImageError(SharpenError):
    """Raised when the input image is not a finite, rectangular 2-D array."""


def _coerce_amount(amount):
    """Validate ``amount`` and return it as a float."""
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        raise InvalidAmountError(
            "amount must be a real number in [%r, %r], got %r"
            % (AMOUNT_MIN, AMOUNT_MAX, amount)
        )
    try:
        value = float(amount)
    except (OverflowError, ValueError) as exc:  # pragma: no cover - defensive
        raise InvalidAmountError(
            "amount is not representable: %r" % (amount,)
        ) from exc
    if not math.isfinite(value):
        raise InvalidAmountError("amount must be finite, got %r" % (amount,))
    if value < AMOUNT_MIN or value > AMOUNT_MAX:
        raise InvalidAmountError(
            "amount must lie in [%r, %r], got %r"
            % (AMOUNT_MIN, AMOUNT_MAX, value)
        )
    return value


def _coerce_image(image):
    """Validate ``image`` and return a rectangular list of float rows."""
    if not isinstance(image, (list, tuple)) or len(image) == 0:
        raise InvalidImageError("image must be a non-empty 2-D list of rows")

    grid = []
    width = None
    for row in image:
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise InvalidImageError("every image row must be a non-empty list")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise InvalidImageError("image rows must all have the same length")
        if not all(type(v) is float or type(v) is int for v in row):
            raise InvalidImageError("image pixels must be int or float values")
        values = list(map(float, row))
        if not all(map(math.isfinite, values)):
            raise InvalidImageError(
                "image pixels must be finite (no NaN or Inf)"
            )
        grid.append(values)
    return grid


class Sharpen:
    """Laplacian sharpener with hard overshoot suppression."""

    def kernel(self):
        """Return the 5-point discrete Laplace kernel as a fresh 3x3 list."""
        return [list(row) for row in KERNEL]

    def apply(self, image, amount=1.0):
        """Sharpen ``image`` with strength ``amount`` and return a new image.

        ``amount`` must lie in ``[0.0, 1.0]``.  ``amount == 0.0`` is an exact
        identity.  The result is clamped to the source image's range, so no
        overshoot survives.
        """
        grid = _coerce_image(image)
        strength = _coerce_amount(amount)
        if strength == 0.0:
            return [list(row) for row in grid]
        lo, hi = min(map(min, grid)), max(map(max, grid))
        return self._sharpen(grid, strength, lo, hi)

    def overshoot(self, image, amount=1.0):
        """Return the maximum overshoot of the sharpened image as a float.

        Overshoot is the largest excursion of the sharpened result outside the
        source image's ``[min, max]`` range, measured from the actual result
        rather than assumed.
        """
        grid = _coerce_image(image)
        strength = _coerce_amount(amount)
        if strength == 0.0:
            return 0.0
        lo, hi = min(map(min, grid)), max(map(max, grid))
        result = self._sharpen(grid, strength, lo, hi)
        out_lo = min(map(min, result))
        out_hi = max(map(max, result))
        return float(max(0.0, out_hi - hi, lo - out_lo))

    @staticmethod
    def _sharpen(grid, amount, lo, hi):
        """Apply the Laplace correction, clamped to ``[lo, hi]``.

        Border pixels replicate the nearest sample (Neumann boundary), which is
        what convolution with the kernel under edge extension yields.
        """
        n = len(grid)
        out = []
        for i in range(n):
            row = grid[i]
            up = grid[i - 1] if i > 0 else row
            down = grid[i + 1] if i + 1 < n else row
            w = len(row)
            if w == 1:
                r = row[0]
                x = r - amount * (up[0] + down[0] - 2.0 * r)
                out.append([lo if x < lo else hi if x > hi else x])
                continue
            interior = [
                lo if x < lo else hi if x > hi else x
                for x in (
                    r - amount * (u + d + l + rr - 4.0 * r)
                    for u, d, r, l, rr in zip(
                        up[1:-1], down[1:-1], row[1:-1], row[:-2], row[2:]
                    )
                )
            ]
            x = row[0] - amount * (
                up[0] + down[0] + row[0] + row[1] - 4.0 * row[0]
            )
            first = lo if x < lo else hi if x > hi else x
            x = row[-1] - amount * (
                up[-1] + down[-1] + row[-2] + row[-1] - 4.0 * row[-1]
            )
            last = lo if x < lo else hi if x > hi else x
            out.append([first] + interior + [last])
        return out
