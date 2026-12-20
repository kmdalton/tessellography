"""
Symmetry operators of the plane.

An operator maps fractional coordinates as ``x' = R x + t`` where ``R`` is an
integer 2x2 matrix and ``t`` is a translation. Translations are stored as
integer numerators over :data:`DEN` so that arithmetic on operators is exact.

Miller indices are row vectors and transform as ``h' = h R``. Under the
operator, structure factors obey ``F(h R) = F(h) exp(-2 pi i h.t)``.
"""
import re
from fractions import Fraction
import numpy as np

#: Common denominator for translations; 12 covers 1/2, 1/3, 1/4 and 1/6.
DEN = 12

_TERM = re.compile(r"([+-]?)\s*(\d+(?:\.\d+)?(?:/\d+)?)?\s*\*?\s*([xy])?", re.I)


def _parse_expression(expr):
    """Parse one pair component like ``-x+y+1/2`` into ([rx, ry], t)."""
    s = expr.replace(" ", "").lower()
    if not s:
        raise ValueError(f"Empty operator component in {expr!r}")
    rot = [Fraction(0), Fraction(0)]
    tran = Fraction(0)
    pos = 0
    while pos < len(s):
        m = _TERM.match(s, pos)
        if m is None or m.end() == pos:
            raise ValueError(f"Cannot parse operator component {expr!r}")
        sign, number, var = m.groups()
        if number is None and var is None:
            raise ValueError(f"Cannot parse operator component {expr!r}")
        value = Fraction(1) if number is None else Fraction(number)
        if sign == "-":
            value = -value
        if var is None:
            tran += value
        else:
            rot["xy".index(var)] += value
        pos = m.end()
    return rot, tran


def _format_expression(rot, tran):
    out = ""
    for coeff, var in zip(rot, "xy"):
        if coeff == 0:
            continue
        sign = "-" if coeff < 0 else "+"
        mag = "" if abs(coeff) == 1 else str(abs(coeff))
        out += f"{sign}{mag}{var}"
    t = Fraction(int(tran), DEN)
    if t != 0:
        sign = "-" if t < 0 else "+"
        out += f"{sign}{abs(t)}"
    if out == "":
        out = "0"
    return out.lstrip("+")


class Op:
    """
    A plane symmetry operator, modelled on ``gemmi.Op``.

    Parameters
    ----------
    pair : str, optional
        Operator in coordinate-pair notation, e.g. ``"-y,x-y"`` or
        ``"-x+1/2,y+1/2"``. Defaults to the identity.

    Attributes
    ----------
    rot : np.ndarray
        Integer 2x2 rotation matrix ``R``.
    tran : np.ndarray
        Integer translation numerators; the translation is ``tran / DEN``.
    """

    DEN = DEN

    def __init__(self, pair="x,y"):
        parts = pair.split(",")
        if len(parts) != 2:
            raise ValueError(f"Plane operators have two components, got {pair!r}")
        rot, tran = [], []
        for part in parts:
            r, t = _parse_expression(part)
            if any(x.denominator != 1 for x in r):
                raise ValueError(f"Rotation part of {pair!r} must be integer")
            if (t * DEN).denominator != 1:
                raise ValueError(f"Translation in {pair!r} is not a multiple of 1/{DEN}")
            rot.append([int(x) for x in r])
            tran.append(int(t * DEN))
        self.rot = np.array(rot, dtype=int)
        self.tran = np.array(tran, dtype=int)

    @classmethod
    def from_arrays(cls, rot, tran=(0, 0)):
        """Build an operator from ``rot`` (integer 2x2) and ``tran`` (numerators over DEN)."""
        op = cls.__new__(cls)
        op.rot = np.array(rot, dtype=int).reshape(2, 2)
        op.tran = np.array(tran, dtype=int).reshape(2)
        return op

    @classmethod
    def from_matrix(cls, rot, tran=(0.0, 0.0)):
        """Build an operator from a rotation matrix and a fractional translation."""
        tran = np.asarray(tran, dtype=float) * DEN
        rounded = np.round(tran)
        if not np.allclose(tran, rounded, atol=1e-6):
            raise ValueError(f"Translation {tran / DEN} is not a multiple of 1/{DEN}")
        return cls.from_arrays(np.round(rot), rounded)

    # --- representation -------------------------------------------------
    def pair(self):
        """Return the operator in coordinate-pair notation."""
        return ",".join(_format_expression(r, t) for r, t in zip(self.rot, self.tran))

    def __repr__(self):
        return f'<tessellography.Op("{self.pair()}")>'

    def __str__(self):
        return self.pair()

    @property
    def translation(self):
        """The translation as floats."""
        return self.tran / DEN

    def float_seitz(self):
        """The 3x3 augmented (Seitz) matrix with float entries."""
        out = np.eye(3)
        out[:2, :2] = self.rot
        out[:2, 2] = self.translation
        return out

    def seitz(self):
        """The 3x3 augmented matrix as a nested list of :class:`fractions.Fraction`."""
        rows = [[Fraction(int(r)) for r in row] + [Fraction(int(t), DEN)]
                for row, t in zip(self.rot, self.tran)]
        return rows + [[Fraction(0), Fraction(0), Fraction(1)]]

    # --- algebra ---------------------------------------------------------
    def __eq__(self, other):
        if isinstance(other, str):
            other = Op(other)
        if not isinstance(other, Op):
            return NotImplemented
        return np.array_equal(self.rot, other.rot) and np.array_equal(self.tran, other.tran)

    def __hash__(self):
        return hash((tuple(self.rot.flatten()), tuple(self.tran)))

    def combine(self, other):
        """Return ``self * other``: ``other`` is applied first, then ``self``."""
        rot = self.rot @ other.rot
        tran = self.rot @ other.tran + self.tran
        return Op.from_arrays(rot, tran)

    def __mul__(self, other):
        if isinstance(other, str):
            other = Op(other)
        return self.combine(other)

    def wrap(self):
        """Return a copy with the translation reduced to ``[0, 1)``."""
        return Op.from_arrays(self.rot, np.mod(self.tran, DEN))

    def inverse(self):
        """Return the inverse operator."""
        inv = np.linalg.inv(self.rot)
        rinv = np.round(inv).astype(int)
        if not np.allclose(inv, rinv):
            raise ValueError("Rotation part is not unimodular")
        return Op.from_arrays(rinv, -rinv @ self.tran)

    def translated(self, tran):
        """Return a copy with ``tran`` (numerators over DEN) added to the translation."""
        return Op.from_arrays(self.rot, self.tran + np.asarray(tran, dtype=int))

    def add_centering(self, tran):
        """Return the operator combined with centring vector ``tran`` (over DEN), wrapped."""
        return self.translated(tran).wrap()

    def negated_rot(self):
        """Return the operator with ``-R`` (the Friedel-related operator on indices)."""
        return Op.from_arrays(-self.rot, self.tran)

    # --- classification --------------------------------------------------
    def det_rot(self):
        """Determinant of ``R``: +1 for proper rotations, -1 for reflections."""
        return int(round(np.linalg.det(self.rot)))

    def rot_order(self):
        """Order of the linear part ``R`` (1, 2, 3, 4 or 6)."""
        m = np.eye(2, dtype=int)
        for n in range(1, 7):
            m = m @ self.rot
            if np.array_equal(m, np.eye(2, dtype=int)):
                return n
        raise ValueError(f"{self} is not a crystallographic operator")

    def rot_type(self):
        """
        Crystallographic type of the linear part: 1, 2, 3, 4, 6 for rotations
        and -1 for reflections (``m``).
        """
        if self.det_rot() < 0:
            return -1
        return self.rot_order()

    def is_identity(self):
        return np.array_equal(self.rot, np.eye(2, dtype=int)) and not self.tran.any()

    def is_pure_translation(self):
        return np.array_equal(self.rot, np.eye(2, dtype=int))

    # --- application -----------------------------------------------------
    def apply_to_xy(self, xy):
        """Apply to fractional coordinates of shape ``(2,)`` or ``(n, 2)``."""
        xy = np.asarray(xy, dtype=float)
        return xy @ self.rot.T + self.translation

    def apply_to_hk(self, hk):
        """Apply to Miller indices of shape ``(2,)`` or ``(n, 2)``: ``h' = h R``."""
        hk = np.asarray(hk)
        return hk @ self.rot

    def apply_to_hk_without_division(self, hk):
        """Alias of :meth:`apply_to_hk` kept for parity with gemmi."""
        return self.apply_to_hk(hk)

    def phase_shift(self, hk):
        """Phase shift ``-2 pi h.t`` in radians such that ``F(hR) = F(h) exp(i shift)``."""
        hk = np.asarray(hk)
        return -2.0 * np.pi * (hk @ self.tran) / DEN

    def translation_phase_integer(self, hk):
        """``h.t`` in units of ``1/DEN``; zero modulo DEN means no phase change."""
        return np.asarray(hk) @ self.tran


def identity():
    """The identity operator."""
    return Op("x,y")
