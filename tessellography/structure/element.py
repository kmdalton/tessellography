"""
Chemical elements and their X-ray form factors.

Tessellography's "Flatland" atoms are the projections of spherical atoms onto
the plane. The 2D Fourier transform of a projected spherically symmetric
density equals the 3D transform restricted to the plane, so the usual
International Tables (IT92) four-Gaussian form factors apply unchanged:

    f0(s) = sum_i a_i exp(-b_i s^2 / 4) + c,   s = 1/d

Anomalous corrections f', f'' at Cu K-alpha (Cromer-Liberman) are included
for anomalous-scattering demonstrations.
"""
import csv
import os
import numpy as np

_DATA = os.path.join(os.path.dirname(__file__), "..", "data", "elements.csv")


def _load():
    table = {}
    with open(_DATA) as f:
        for row in csv.DictReader(f):
            table[row["symbol"].upper()] = row
    return table


_TABLE = _load()


class Element:
    """
    A chemical element, modelled on ``gemmi.Element``.

    Parameters
    ----------
    symbol : str or int
        Element symbol (case-insensitive) or atomic number.
    """

    def __init__(self, symbol):
        if isinstance(symbol, Element):
            symbol = symbol.name
        if isinstance(symbol, (int, np.integer)):
            matches = [r for r in _TABLE.values() if int(r["Z"]) == int(symbol)]
            if not matches:
                raise ValueError(f"Unknown atomic number {symbol}")
            row = matches[0]
        else:
            row = _TABLE.get(str(symbol).strip().upper())
            if row is None:
                raise ValueError(f"Unknown element {symbol!r}")
        self.name = row["symbol"]
        self.atomic_number = int(row["Z"])
        self.weight = float(row["weight"])
        self.covalent_r = float(row["covalent_r"])
        self.a = np.array([float(row[f"a{i}"]) for i in range(1, 5)])
        self.b = np.array([float(row[f"b{i}"]) for i in range(1, 5)])
        self.c = float(row["c"])
        self.fprime = float(row["fp_cuka"])
        self.fdoubleprime = float(row["fpp_cuka"])

    def __repr__(self):
        return f"<tessellography.Element: {self.name}>"

    def __eq__(self, other):
        if isinstance(other, str):
            other = Element(other)
        return isinstance(other, Element) and other.atomic_number == self.atomic_number

    def __hash__(self):
        return hash(self.atomic_number)

    @property
    def Z(self):
        return self.atomic_number

    def f0(self, s2, b_iso=0.0):
        """
        Normal scattering factor at ``s2 = 1/d^2``, optionally including an
        isotropic displacement factor ``exp(-B s^2 / 4)``.
        """
        s2 = np.asarray(s2, dtype=float)
        out = np.sum(self.a * np.exp(-np.multiply.outer(s2, self.b) / 4.0), axis=-1) + self.c
        return out * np.exp(-b_iso * s2 / 4.0)

    def density_gaussians(self, b_iso=0.0):
        """
        Real-space representation as Gaussians: returns ``(amplitudes, widths)``
        such that ``rho(r) = sum_i A_i exp(-4 pi^2 r^2 / w_i)`` and ``w_i = b_i + B``.
        The constant term ``c`` is treated as a Gaussian of width ``B`` alone.
        """
        a = np.append(self.a, self.c)
        w = np.append(self.b, 0.0) + b_iso
        with np.errstate(divide="ignore"):
            return a * 4.0 * np.pi / w, w


def element_table():
    """All available element symbols."""
    return [r["symbol"] for r in _TABLE.values()]
