"""Multi-level Otsu thresholding with a one-dimensional dynamic program.

The image is quantised into ``bins`` intensity levels (256 by default).  A
histogram is built once and every quantity needed by Otsu's criterion is read
from cumulative sums of that histogram -- no region is ever summed twice.

For ``k`` thresholds (``k + 1`` classes) the optimal split is found with the
classic 1-D DP

    dp[c][i] = max over p < i of dp[c - 1][p] + score(p, i)

where ``score(p, i) = S(p, i) ** 2 / W(p, i)`` is the contribution of the
class covering levels ``[p, i)``.  The final between-class variance is

    dp[k + 1][L] - S(0, L) ** 2

This is O(L**2 * k) time and O(L * k) space.  Only the Python standard library
is used.

Threshold values returned to the caller are the midpoints between the two
closest occupied intensity levels on either side of each class boundary, so
they are strictly increasing and lie in ``[0, 1]``.  For the tiny image
``[[0, 0], [1, 1]]`` this gives the intuitive split value ``0.5``.

A histogram with a single occupied level is degenerate (the image cannot be
split).  In that case a single threshold -- the mean intensity -- is returned
and the threshold container (and the :class:`Threshold` instance) is marked
with ``degenerate = True``.
"""

from __future__ import annotations

import itertools
import math

DEFAULT_BINS = 256

_NEG_INF = float("-inf")


class ThresholdError(ValueError):
    """Base class for every validation error raised by this module.

    All subclasses are :class:`ValueError` subclasses so that callers can use
    a single ``except ValueError``.  The ``code`` attribute and the distinct
    subclasses make the individual failures programmatically distinguishable.
    """

    code = "threshold_error"


class InvalidImageError(ThresholdError):
    """The image is not a non-empty, rectangular sequence of values in [0, 1]."""

    code = "invalid_image"


class InvalidHistogramError(ThresholdError):
    """The histogram is empty, negative, non-numeric or has zero total weight."""

    code = "invalid_histogram"


class InvalidSplitError(ThresholdError):
    """A split index is not an integer in ``[0, len(hist)]``."""

    code = "invalid_split"


class InvalidLevelsError(ThresholdError):
    """Base class for invalid numbers of requested thresholds."""

    code = "invalid_levels"


class LevelsNotIntegerError(InvalidLevelsError):
    """The number of levels is not an integer."""

    code = "levels_not_integer"


class LevelsOutOfRangeError(InvalidLevelsError):
    """The number of levels is zero or negative."""

    code = "levels_out_of_range"


class LevelsTooLargeError(InvalidLevelsError):
    """More thresholds were requested than the histogram can support."""

    code = "levels_too_large"


class ThresholdValue(float):
    """A float threshold carrying result metadata.

    It behaves exactly like a ``float`` but also exposes ``degenerate`` (True
    when the histogram had a single occupied level) and ``variance`` (the
    maximised between-class variance).  This is what :meth:`Threshold.otsu`
    returns, so a degenerate result can be detected either from the value
    itself or from ``Threshold.degenerate``.
    """

    __slots__ = ("degenerate", "variance")

    def __new__(cls, value, *, degenerate=False, variance=0.0):
        self = super().__new__(cls, value)
        self.degenerate = bool(degenerate)
        self.variance = float(variance)
        return self


class Thresholds(list):
    """A list of thresholds carrying result metadata.

    It behaves exactly like a normal ``list`` (comparisons, slicing, indexing)
    but also exposes:

    ``degenerate``
        True when the histogram had a single occupied level and only one
        threshold could be produced.
    ``variance``
        The maximised between-class variance for the returned split.
    ``levels``
        The requested number of thresholds.
    ``bins``
        Number of histogram bins used to quantise the image.
    """

    __slots__ = ("degenerate", "variance", "levels", "bins")

    def __init__(
        self,
        values=(),
        *,
        degenerate=False,
        variance=0.0,
        levels=None,
        bins=None,
    ):
        super().__init__(values)
        self.degenerate = bool(degenerate)
        self.variance = float(variance)
        self.levels = levels
        self.bins = bins


class Threshold:
    """Otsu thresholding for images whose samples lie in ``[0, 1]``."""

    def __init__(self, bins=DEFAULT_BINS):
        if isinstance(bins, bool) or not isinstance(bins, int):
            raise ThresholdError("bins must be an integer")
        if bins < 2:
            raise ThresholdError("bins must be at least 2")
        self.bins = bins
        # Result metadata of the most recent call.
        self.degenerate = False
        self.variance = 0.0
        self.thresholds = []

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _check_levels(levels, bins):
        if isinstance(levels, bool) or not isinstance(levels, int):
            raise LevelsNotIntegerError(
                "levels must be an integer, got %r" % (levels,)
            )
        if levels <= 0:
            raise LevelsOutOfRangeError(
                "levels must be positive, got %d" % levels
            )
        if levels > bins - 1:
            raise LevelsTooLargeError(
                "levels=%d exceeds the maximum of %d for %d bins"
                % (levels, bins - 1, bins)
            )

    @staticmethod
    def _value(v):
        """Return *v* as a float in [0, 1] or raise InvalidImageError."""
        if type(v) is float:
            if not (0.0 <= v <= 1.0):  # False for NaN as well
                raise InvalidImageError(
                    "image samples must be finite values in [0, 1]"
                )
            return v
        if type(v) is int:
            if v < 0 or v > 1:
                raise InvalidImageError(
                    "image samples must be finite values in [0, 1]"
                )
            return float(v)
        try:
            fv = float(v)
        except (TypeError, ValueError):
            raise InvalidImageError(
                "image samples must be real numbers in [0, 1]"
            ) from None
        if not math.isfinite(fv) or not (0.0 <= fv <= 1.0):
            raise InvalidImageError(
                "image samples must be finite values in [0, 1]"
            )
        return fv

    @classmethod
    def _histogram(cls, image, bins):
        """Quantise *image* and return ``(hist, mean)``.

        Accepts a 1-D iterable of samples or a 2-D rectangular iterable of
        rows.  Validation, histogram accumulation and the exact mean are all
        computed in a single pass over the pixels.
        """
        if image is None:
            raise InvalidImageError("image must not be None")
        if isinstance(image, (list, tuple)):
            rows = image
        else:
            try:
                rows = list(image)
            except TypeError:
                raise InvalidImageError(
                    "image must be a sequence of rows"
                ) from None
        if not rows:
            raise InvalidImageError("image must not be empty")

        first = rows[0]
        if isinstance(first, (list, tuple)):
            width = len(first)
            if width == 0:
                raise InvalidImageError("image rows must not be empty")
            for row in rows:
                if not isinstance(row, (list, tuple)):
                    try:
                        row = list(row)
                    except TypeError:
                        raise InvalidImageError(
                            "image must be a rectangular sequence of rows"
                        ) from None
                if len(row) != width:
                    raise InvalidImageError(
                        "image must be rectangular"
                    )
            values = itertools.chain.from_iterable(rows)
        else:
            values = rows

        hist = [0] * bins
        total = 0.0
        count = 0
        check = cls._value
        for value in values:
            v = check(value)
            total += v
            count += 1
            b = int(v * bins)
            if b >= bins:  # only v == 1.0
                b = bins - 1
            hist[b] += 1
        if count == 0:
            raise InvalidImageError("image must contain at least one sample")
        return hist, total / count

    @staticmethod
    def _prefix(hist):
        """Validate *hist* and return normalised cumulative sums.

        Returns ``(W, S)`` where ``W[i]`` is the total weight of levels
        ``[0, i)`` and ``S[i]`` its first moment, both normalised so that
        ``W[L] == 1``.  Each is computed once with a running accumulation and
        reused by every candidate split.
        """
        try:
            n = len(hist)
        except TypeError:
            raise InvalidHistogramError(
                "hist must be a sequence of non-negative numbers"
            ) from None
        if n == 0:
            raise InvalidHistogramError("hist must not be empty")

        W = [0.0] * (n + 1)
        S = [0.0] * (n + 1)
        acc_w = 0.0
        acc_s = 0.0
        scale = 1.0 / (n - 1) if n > 1 else 0.0
        for i, h in enumerate(hist):
            try:
                weight = float(h)
            except (TypeError, ValueError):
                raise InvalidHistogramError(
                    "hist entries must be real numbers"
                ) from None
            if not math.isfinite(weight) or weight < 0.0:
                raise InvalidHistogramError(
                    "hist entries must be finite and non-negative"
                )
            acc_w += weight
            acc_s += weight * (i * scale)
            W[i + 1] = acc_w
            S[i + 1] = acc_s
        if acc_w <= 0.0:
            raise InvalidHistogramError("hist must have positive total weight")

        inv = 1.0 / acc_w
        W = [w * inv for w in W]
        S = [s * inv for s in S]
        return W, S

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def between_class(self, hist, t):
        """Between-class variance for a single split of *hist* at index *t*.

        Levels ``[0, t)`` form the lower class and ``[t, len(hist))`` the
        upper class.  The variance is computed in normalised intensity units
        from cumulative sums (the histogram is never re-summed per query).

        Returns ``0.0`` when either class is empty; raises :class:`ValueError`
        for an invalid histogram or split index.
        """
        W, S = self._prefix(hist)
        n = len(hist)
        if isinstance(t, bool) or not isinstance(t, int):
            raise InvalidSplitError("split index must be an integer")
        if t < 0 or t > n:
            raise InvalidSplitError(
                "split index %d is outside [0, %d]" % (t, n)
            )
        w0 = W[t]
        w1 = W[n] - W[t]
        if w0 <= 0.0 or w1 <= 0.0:
            return 0.0
        mu0 = S[t] / w0
        mu1 = (S[n] - S[t]) / w1
        variance = w0 * w1 * (mu0 - mu1) * (mu0 - mu1)
        if variance < 0.0:  # guard against tiny negative round-off
            return 0.0
        return float(variance)

    def otsu(self, image):
        """Return the optimal single threshold for *image*.

        The result is a :class:`ThresholdValue` (a ``float`` subclass) whose
        ``degenerate`` attribute is True when the histogram had a single
        occupied level.
        """
        hist, mean = self._histogram(image, self.bins)
        occupied = sum(1 for h in hist if h)
        if occupied <= 1:
            self.degenerate = True
            self.variance = 0.0
            self.thresholds = [float(mean)]
            return ThresholdValue(mean, degenerate=True, variance=0.0)

        W, S = self._prefix(hist)
        bounds, variance = self._dp(W, S, 2)
        threshold = self._extract_thresholds(hist, bounds)[0]
        self.degenerate = False
        self.variance = variance
        self.thresholds = [threshold]
        return ThresholdValue(threshold, degenerate=False, variance=variance)

    def multi(self, image, levels):
        """Return *levels* strictly increasing Otsu thresholds for *image*.

        The result is a :class:`Thresholds` list (a ``list`` subclass) whose
        ``degenerate`` attribute signals that the histogram had a single
        occupied level.  In that case a one-element list containing the mean
        intensity is returned instead of *levels* thresholds.
        """
        self._check_levels(levels, self.bins)
        hist, mean = self._histogram(image, self.bins)
        occupied = sum(1 for h in hist if h)

        if occupied <= 1:
            self.degenerate = True
            self.variance = 0.0
            self.thresholds = [float(mean)]
            return Thresholds(
                [float(mean)],
                degenerate=True,
                variance=0.0,
                levels=levels,
                bins=self.bins,
            )

        if levels > occupied - 1:
            raise LevelsTooLargeError(
                "levels=%d needs %d distinct intensity levels, image has %d"
                % (levels, levels + 1, occupied)
            )

        W, S = self._prefix(hist)
        bounds, variance = self._dp(W, S, levels + 1)
        thresholds = self._extract_thresholds(hist, bounds)
        self.degenerate = False
        self.variance = variance
        self.thresholds = list(thresholds)
        return Thresholds(
            thresholds,
            degenerate=False,
            variance=variance,
            levels=levels,
            bins=self.bins,
        )

    # ------------------------------------------------------------------
    # Dynamic program
    # ------------------------------------------------------------------
    @staticmethod
    def _dp(W, S, n_classes):
        """Maximise total between-class variance with *n_classes* classes.

        ``W`` and ``S`` are the normalised cumulative weight and first moment
        arrays.  Returns ``(boundaries, variance)`` where ``boundaries`` are
        the ``n_classes - 1`` class start indices (the first class starts at
        0 and the last ends at ``L``).
        """
        n = len(W) - 1
        prev = [_NEG_INF] * (n + 1)
        # One class covering [0, i).
        for i in range(1, n + 1):
            wi = W[i]
            if wi > 0.0:
                prev[i] = S[i] * S[i] / wi

        backs = []
        for c in range(2, n_classes + 1):
            cur = [_NEG_INF] * (n + 1)
            back = [-1] * (n + 1)
            for i in range(c, n + 1):
                si = S[i]
                best = _NEG_INF
                best_p = -1
                for p in range(c - 1, i):
                    pv = prev[p]
                    if pv == _NEG_INF:
                        continue
                    wi = W[i] - W[p]
                    if wi <= 0.0:
                        continue
                    d = si - S[p]
                    value = pv + d * d / wi
                    if value > best:
                        best = value
                        best_p = p
                cur[i] = best
                back[i] = best_p
            backs.append(back)
            prev = cur

        if prev[n] == _NEG_INF:
            raise LevelsTooLargeError(
                "the histogram cannot be split into %d non-empty classes"
                % n_classes
            )

        variance = prev[n] - S[n] * S[n]
        if variance < 0.0:
            variance = 0.0

        bounds = []
        i = n
        for c in range(n_classes, 1, -1):
            p = backs[c - 2][i]
            if p < 0:
                raise LevelsTooLargeError(
                    "the histogram cannot be split into %d non-empty classes"
                    % n_classes
                )
            bounds.append(p)
            i = p
        bounds.reverse()
        return bounds, float(variance)

    @staticmethod
    def _extract_thresholds(hist, bounds):
        """Convert class start indices to midpoints between occupied levels."""
        n = len(hist)
        prev_occ = [-1] * (n + 1)
        last = -1
        for i in range(n):
            prev_occ[i] = last
            if hist[i] > 0:
                last = i
        prev_occ[n] = last

        next_occ = [n] * (n + 1)
        nxt = n
        for i in range(n - 1, -1, -1):
            if hist[i] > 0:
                nxt = i
            next_occ[i] = nxt

        denominator = 2.0 * (n - 1) if n > 1 else 2.0
        thresholds = []
        for p in bounds:
            lo = prev_occ[p]
            hi = next_occ[p]
            if lo < 0 or hi >= n:
                # Cannot happen for a feasible DP solution.
                raise LevelsTooLargeError("class boundary has an empty side")
            thresholds.append(float((lo + hi) / denominator))
        return thresholds
