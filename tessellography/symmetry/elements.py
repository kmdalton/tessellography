"""
Geometric interpretation of plane symmetry operators: rotation points,
mirror lines and glide lines.

Everything here is derived from the operators with exact fractions, so the
elements of any :class:`GroupOps` can be found without tables.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor, gcd
import numpy as np
from .op import Op, DEN

#: Lattice translations ``-_SPAN.._SPAN`` along each axis are combined with the
#: operators; enough to reach every element of the 17 groups.
_SPAN = 3


def intrinsic_translation(op):
    """
    Intrinsic (glide) part of an operator's translation, as fractions.

    For an operator of order ``n`` this is ``(1/n) sum_k R^k t``. It vanishes
    for rotations and is the glide vector for reflections.
    """
    n = op.rot_order()
    t = op.translation
    acc = np.zeros(2)
    m = np.eye(2)
    for _ in range(n):
        acc += m @ t
        m = op.rot @ m
    return acc / n


@dataclass(frozen=True)
class RotationPoint:
    """
    A rotation point.

    Attributes
    ----------
    order : int
        2, 3, 4 or 6: the highest rotation order about this point.
    fract : tuple of Fraction
        Fractional coordinates in ``[0, 1)``.
    """

    order: int
    fract: tuple

    def __repr__(self):
        x, y = self.fract
        return f"<tessellography.RotationPoint {self.order}-fold at ({x}, {y})>"


@dataclass(frozen=True)
class ReflectionLine:
    """
    A mirror or glide line: all points with ``p x + q y = offset``, where
    ``(p, q)`` is the ``normal``.

    The same line repeats at every integer step of ``offset``; the stored one
    lies in ``[0, 1)``.

    Attributes
    ----------
    normal : tuple of int
        Coprime coefficients ``(p, q)`` of the line equation ``p x + q y = offset``.
    offset : Fraction
    glide : tuple of Fraction
        Shortest glide vector (fractional); ``(0, 0)`` for a mirror.
    op : Op
        The operator that reflects across this line and shifts by ``glide``.
    """

    normal: tuple
    offset: Fraction
    glide: tuple
    op: Op

    @property
    def is_mirror(self):
        return not any(self.glide)

    @property
    def is_glide(self):
        return not self.is_mirror

    @property
    def direction(self):
        """Shortest integer vector ``(u, v)`` along the line."""
        p, q = self.normal
        return _canonical_sign((-q, p))

    def equation(self):
        """The line equation as a string, e.g. ``"x-y=1/2"``."""
        lhs = Op.from_arrays([self.normal, (0, 0)]).pair().split(",")[0]
        return f"{lhs}={self.offset}"

    def __repr__(self):
        if self.is_mirror:
            return f"<tessellography.ReflectionLine mirror {self.equation()}>"
        u, v = self.glide
        return f"<tessellography.ReflectionLine glide {self.equation()} by ({u}, {v})>"

    def segments(self, xlim=(0, 1), ylim=(0, 1)):
        """
        Every lattice repeat of the line, clipped to a box in fractional
        coordinates (by default one unit cell, edges included).

        Returns an array of shape ``(n, 2, 2)``: ``n`` segments, two end
        points each. Lines that only touch a corner are left out.
        """
        n, d = np.array(self.normal), np.array(self.direction)
        corners = [n[0] * x + n[1] * y for x in xlim for y in ylim]
        first, last = ceil(min(corners) - self.offset), floor(max(corners) - self.offset)
        out = []
        for shift in range(first, last + 1):
            # Closest point to the origin of fractional space, then walk along d
            x0 = n * float(self.offset + shift) / (n @ n)
            lo, hi = -np.inf, np.inf
            for x, step, (a, b) in zip(x0, d, (xlim, ylim)):
                if step:
                    s = sorted(((a - x) / step, (b - x) / step))
                    lo, hi = max(lo, s[0]), min(hi, s[1])
            if hi - lo > 1e-9:
                out.append([x0 + lo * d, x0 + hi * d])
        return np.array(out).reshape(-1, 2, 2)


def _canonical_sign(v):
    """Flip an integer vector so that its first nonzero component is positive."""
    return tuple(int(x) for x in v) if tuple(v) > (0, 0) else tuple(-int(x) for x in v)


def _with_lattice_translations(op):
    for i in range(-_SPAN, _SPAN + 1):
        for j in range(-_SPAN, _SPAN + 1):
            yield op.translated((i * DEN, j * DEN))


def _fixed_point(op):
    """The point left in place by a rotation: ``x = (I - R)^-1 t``, wrapped into the cell."""
    (a, b), (c, d) = (np.eye(2, dtype=int) - op.rot).tolist()
    tx, ty = op.tran.tolist()
    det = (a * d - b * c) * DEN
    return Fraction(d * tx - b * ty, det) % 1, Fraction(a * ty - c * tx, det) % 1


def rotation_points(ops):
    """
    All rotation points in one unit cell, highest order first.

    Parameters
    ----------
    ops : iterable of Op
        The operators of a plane group, centred copies included.
    """
    order = {}
    for op in ops:
        if op.det_rot() < 0 or op.is_pure_translation():
            continue
        n = op.rot_order()
        for moved in _with_lattice_translations(op):
            x = _fixed_point(moved)
            # A 6-fold point also carries 3- and 2-folds, and a 4-fold a 2-fold
            order[x] = max(order.get(x, 1), n)
    return [RotationPoint(n, x) for x, n in sorted(order.items(), key=lambda i: (-i[1], i[0]))]


def reflection_lines(ops):
    """
    All mirror and glide lines that are distinct modulo lattice translations,
    mirrors first.

    A line that carries a mirror also carries glides by whole lattice
    vectors; only the mirror is reported.

    Parameters
    ----------
    ops : iterable of Op
        The operators of a plane group, centred copies included.
    """
    best = {}
    for op in ops:
        if op.det_rot() > 0:
            continue
        # Both rows of I - R are multiples of the line normal
        rows = (np.eye(2, dtype=int) - op.rot).tolist()
        p, q = next(r for r in rows if any(r))
        normal = _canonical_sign((p // gcd(p, q), q // gcd(p, q)))
        for moved in _with_lattice_translations(op):
            offset = Fraction(int(np.dot(normal, moved.tran)), 2 * DEN)
            if not 0 <= offset < 1:
                continue
            glide = tuple(Fraction(int(g), 2 * DEN) for g in moved.tran + moved.rot @ moved.tran)
            # Shortest glide wins; of +g and -g keep the one along ``direction``
            rank = (sum(abs(g) for g in glide), glide < (0, 0))
            key = (normal, offset)
            if key not in best or rank < best[key][0]:
                best[key] = (rank, ReflectionLine(normal, offset, glide, moved))
    lines = [line for _, line in best.values()]
    return sorted(lines, key=lambda l: (l.is_glide, tuple(-n for n in l.normal), l.offset))
