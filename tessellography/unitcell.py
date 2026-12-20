"""
Plane unit cells, modelled on ``gemmi.UnitCell``.
"""
import numpy as np


class UnitCell:
    """
    A 2D unit cell with edges ``a``, ``b`` (Angstrom) and angle ``gamma`` (degrees).

    The orthogonalisation convention puts ``a`` along Cartesian x and ``b``
    in the xy-plane at angle ``gamma`` from ``a``.
    """

    def __init__(self, a, b, gamma=90.0):
        self.a = float(a)
        self.b = float(b)
        self.gamma = float(gamma)
        if self.a <= 0 or self.b <= 0 or not 0 < self.gamma < 180:
            raise ValueError(f"Invalid cell {self.parameters}")

    # --- basics ----------------------------------------------------------
    @property
    def parameters(self):
        return (self.a, self.b, self.gamma)

    def __iter__(self):
        return iter(self.parameters)

    def __repr__(self):
        return f"<tessellography.UnitCell({self.a:g}, {self.b:g}, {self.gamma:g})>"

    def __eq__(self, other):
        if not isinstance(other, UnitCell):
            return NotImplemented
        return np.allclose(self.parameters, other.parameters)

    def approx(self, other, epsilon=1e-3):
        return np.allclose(self.parameters, other.parameters, atol=epsilon)

    @property
    def area(self):
        """Cell area in square Angstrom (the 2D 'volume')."""
        return self.a * self.b * np.sin(np.deg2rad(self.gamma))

    @property
    def volume(self):
        """Alias of :attr:`area` for parity with gemmi."""
        return self.area

    # --- matrices --------------------------------------------------------
    @property
    def orth(self):
        """Orthogonalisation matrix ``O``: ``r = O x`` for fractional ``x``."""
        cg = np.cos(np.deg2rad(self.gamma))
        sg = np.sin(np.deg2rad(self.gamma))
        return np.array([
            [self.a, self.b * cg],
            [0.0, self.b * sg],
        ])

    @property
    def frac(self):
        """Fractionalisation matrix ``O^-1``."""
        return np.linalg.inv(self.orth)

    @property
    def B(self):
        """Reciprocal basis matrix: ``s = B h`` is the Cartesian scattering vector."""
        return self.frac.T

    @property
    def metric_tensor(self):
        """Real-space metric tensor ``G = O^T O``."""
        return self.orth.T @ self.orth

    @property
    def reciprocal_metric_tensor(self):
        return np.linalg.inv(self.metric_tensor)

    def reciprocal(self):
        """The reciprocal cell ``(a*, b*, gamma*)`` as a :class:`UnitCell` (1/Angstrom)."""
        Gs = self.reciprocal_metric_tensor
        astar, bstar = np.sqrt(Gs[0, 0]), np.sqrt(Gs[1, 1])
        gstar = np.rad2deg(np.arccos(Gs[0, 1] / (astar * bstar)))
        return UnitCell(astar, bstar, gstar)

    # --- coordinates -----------------------------------------------------
    def orthogonalize(self, fract):
        """Fractional ``(..., 2)`` -> Cartesian ``(..., 2)``."""
        return np.asarray(fract, dtype=float) @ self.orth.T

    def fractionalize(self, xy):
        """Cartesian ``(..., 2)`` -> fractional ``(..., 2)``."""
        return np.asarray(xy, dtype=float) @ self.frac.T

    def distance(self, f1, f2, periodic=True):
        """Distance in Angstrom between fractional positions (minimum image if periodic)."""
        d = np.asarray(f1, dtype=float) - np.asarray(f2, dtype=float)
        if periodic:
            d = d - np.round(d)
        return np.linalg.norm(self.orthogonalize(d), axis=-1)

    # --- reciprocal space ------------------------------------------------
    def calculate_1_d2(self, hk):
        """``1/d^2`` for Miller indices of shape ``(2,)`` or ``(n, 2)``."""
        hk = np.asarray(hk, dtype=float)
        return np.einsum("...i,ij,...j->...", hk, self.reciprocal_metric_tensor, hk)

    def calculate_d(self, hk):
        """Resolution ``d`` (Angstrom). ``(0, 0)`` gives ``inf``."""
        with np.errstate(divide="ignore"):
            return 1.0 / np.sqrt(self.calculate_1_d2(hk))

    def calculate_s(self, hk):
        """Cartesian scattering vectors ``s = B h`` of shape ``(..., 2)``."""
        return np.asarray(hk, dtype=float) @ self.B.T

    def get_hk_limits(self, dmin):
        """Largest ``|h|`` and ``|k|`` that can reach resolution ``dmin``."""
        return int(np.floor(self.a / dmin)), int(np.floor(self.b / dmin))

    def generate_hk(self, dmin, include_000=False):
        """All Miller indices with ``d >= dmin`` as an ``(n, 2)`` integer array."""
        hmax, kmax = self.get_hk_limits(dmin)
        h, k = np.mgrid[-hmax:hmax + 1, -kmax:kmax + 1]
        hk = np.column_stack((h.ravel(), k.ravel()))
        keep = self.calculate_1_d2(hk) <= 1.0 / dmin**2 + 1e-12
        if not include_000:
            keep &= np.any(hk != 0, axis=1)
        return hk[keep]

    # --- symmetry --------------------------------------------------------
    def is_compatible_with_planegroup(self, planegroup, tol=1e-3):
        from .symmetry import PlaneGroup
        return PlaneGroup(planegroup).is_compatible_cell(self, tol)

    def is_crystal(self):
        return True
