"""
Periodic maps on a grid over the unit cell, modelled on gemmi's ``FloatGrid``
and ``ReciprocalComplexGrid``.

Grid point ``[u, v]`` sits at fractional coordinate ``(u/nu, v/nv)``.
Reciprocal grids store ``F(h, k)`` at index ``[h mod nu, k mod nv]``.
"""
import numpy as np
from .unitcell import UnitCell
from .symmetry import PlaneGroup


def good_fft_size(n, factor=1):
    """Smallest m >= n that is a multiple of ``factor`` and has only prime factors 2, 3, 5."""
    m = max(int(np.ceil(n / factor)) * factor, factor)
    while True:
        r = m
        for p in (2, 3, 5):
            while r % p == 0:
                r //= p
        if r == 1:
            return m
        m += factor


def _symmetry_compatible_size(min_size, planegroup):
    """Round ``(nu, nv)`` up to FFT-friendly sizes compatible with the plane group."""
    ops = planegroup.operations()
    fu, fv = ops.find_grid_factors()
    nu, nv = min_size
    if ops.requires_square_grid():
        nu = nv = max(nu, nv)
    nu, nv = good_fft_size(nu, fu), good_fft_size(nv, fv)
    if ops.requires_square_grid():
        nu = nv = max(nu, nv)
    return int(nu), int(nv)


class _GridBase:
    _dtype = float

    def __init__(self, *args):
        """
        ``Grid()``, ``Grid(nu, nv)`` or ``Grid(array, unit_cell, planegroup)``.
        """
        self.unit_cell = UnitCell(1.0, 1.0, 90.0)
        self.planegroup = PlaneGroup("p1")
        if len(args) == 0:
            self.array = np.zeros((0, 0), dtype=self._dtype)
        elif len(args) == 2 and all(isinstance(a, (int, np.integer)) for a in args):
            self.array = np.zeros(args, dtype=self._dtype)
        elif 1 <= len(args) <= 3:
            self.array = np.array(args[0], dtype=self._dtype)
            if len(args) > 1 and args[1] is not None:
                self.set_unit_cell(args[1])
            if len(args) > 2 and args[2] is not None:
                self.planegroup = PlaneGroup(args[2])
        else:
            raise TypeError("Expected Grid(), Grid(nu, nv) or Grid(array, unit_cell, planegroup)")
        if self.array.ndim != 2:
            raise ValueError("Grid data must be 2-dimensional")

    # --- metadata --------------------------------------------------------
    def set_unit_cell(self, cell):
        self.unit_cell = cell if isinstance(cell, UnitCell) else UnitCell(*cell)

    def copy_metadata_from(self, other):
        self.unit_cell = other.unit_cell
        self.planegroup = other.planegroup

    def set_size(self, nu, nv):
        """Resize (and zero) the grid."""
        self.array = np.zeros((nu, nv), dtype=self._dtype)

    @property
    def nu(self):
        return self.array.shape[0]

    @property
    def nv(self):
        return self.array.shape[1]

    @property
    def shape(self):
        return self.array.shape

    @property
    def point_count(self):
        return self.array.size

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.array, dtype=dtype)

    def clone(self):
        return type(self)(self.array.copy(), self.unit_cell, self.planegroup)

    def fill(self, value):
        self.array[...] = value

    def sum(self):
        return self.array.sum()

    def get_value(self, u, v):
        return self.array[u % self.nu, v % self.nv]

    def set_value(self, u, v, value):
        self.array[u % self.nu, v % self.nv] = value

    def _check_symmetry_compatible(self):
        ops = self.planegroup.operations()
        fu, fv = ops.find_grid_factors()
        if self.nu % fu or self.nv % fv:
            raise ValueError(f"Grid {self.shape} is incompatible with {self.planegroup.hm}; "
                             f"sizes must be multiples of {(fu, fv)}")
        if ops.requires_square_grid() and self.nu != self.nv:
            raise ValueError(f"{self.planegroup.hm} requires a square grid (nu == nv)")


class FloatGrid(_GridBase):
    """
    A real-valued periodic map, modelled on ``gemmi.FloatGrid``.

    Construct as ``FloatGrid()``, ``FloatGrid(nu, nv)`` or
    ``FloatGrid(array, unit_cell, planegroup)``.
    """

    def __repr__(self):
        return f"<tessellography.FloatGrid({self.nu}, {self.nv})>"

    # --- sizing ----------------------------------------------------------
    @property
    def spacing(self):
        """Distance between grid planes along each axis (Angstrom)."""
        area = self.unit_cell.area
        return (area / self.unit_cell.b / self.nu, area / self.unit_cell.a / self.nv)

    def set_size_from_spacing(self, spacing):
        """Choose the smallest symmetry-compatible size with grid planes at most ``spacing`` apart."""
        cell = self.unit_cell
        heights = (cell.area / cell.b, cell.area / cell.a)
        min_size = [int(np.ceil(h / spacing)) for h in heights]
        self.set_size(*_symmetry_compatible_size(min_size, self.planegroup))

    def setup_from(self, structure, spacing):
        """Take cell and plane group from ``structure`` and size the grid from ``spacing``."""
        self.set_unit_cell(structure.cell)
        self.planegroup = structure.planegroup
        self.set_size_from_spacing(spacing)

    # --- coordinates -----------------------------------------------------
    def get_fractional(self, u, v):
        """Fractional coordinates of grid point ``(u, v)``."""
        return np.array([u / self.nu, v / self.nv])

    point_to_fractional = get_fractional

    def get_position(self, u, v):
        """Cartesian position of grid point ``(u, v)``."""
        return self.unit_cell.orthogonalize(self.get_fractional(u, v))

    point_to_position = get_position

    def fractional_coords(self):
        """Fractional coordinates of every grid point, shape ``(nu, nv, 2)``."""
        u, v = np.meshgrid(np.arange(self.nu) / self.nu, np.arange(self.nv) / self.nv, indexing="ij")
        return np.stack((u, v), axis=-1)

    def interpolate_value(self, fract):
        """Periodic bilinear interpolation at fractional coordinates of shape ``(2,)`` or ``(..., 2)``."""
        fract = np.asarray(fract, dtype=float)
        u = np.mod(fract[..., 0], 1.0) * self.nu
        v = np.mod(fract[..., 1], 1.0) * self.nv
        u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
        du, dv = u - u0, v - v0
        u1, v1 = (u0 + 1) % self.nu, (v0 + 1) % self.nv
        u0, v0 = u0 % self.nu, v0 % self.nv
        a = self.array
        return ((1 - du) * (1 - dv) * a[u0, v0] + du * (1 - dv) * a[u1, v0]
                + (1 - du) * dv * a[u0, v1] + du * dv * a[u1, v1])

    interpolate_values = interpolate_value

    def interpolate_position_array(self, xy):
        """Interpolate at Cartesian positions ``(..., 2)``."""
        return self.interpolate_value(self.unit_cell.fractionalize(xy))

    # --- symmetry --------------------------------------------------------
    def _op_index_maps(self):
        """For each operator, index arrays mapping grid point -> image grid point."""
        self._check_symmetry_compatible()
        u, v = np.meshgrid(np.arange(self.nu), np.arange(self.nv), indexing="ij")
        maps = []
        for op in self.planegroup.operations():
            # x' = R x + t with x = (u/nu, v/nv)
            up = op.rot[0, 0] * u + op.rot[0, 1] * v * self.nu / self.nv + op.translation[0] * self.nu
            vp = op.rot[1, 0] * u * self.nv / self.nu + op.rot[1, 1] * v + op.translation[1] * self.nv
            maps.append((np.rint(up).astype(int) % self.nu, np.rint(vp).astype(int) % self.nv))
        return maps

    def _symmetrize(self, reduce, init):
        acc = np.full_like(self.array, init)
        for up, vp in self._op_index_maps():
            acc = reduce(acc, self.array[up, vp])
        return acc

    def symmetrize_sum(self):
        """Replace each value with the sum over its symmetry images (in place)."""
        self.array = self._symmetrize(np.add, 0.0)

    def symmetrize_avg(self):
        """Replace each value with the average over its symmetry images (in place)."""
        self.array = self._symmetrize(np.add, 0.0) / self.planegroup.order()

    def symmetrize_max(self):
        self.array = self._symmetrize(np.maximum, -np.inf)

    def symmetrize_min(self):
        self.array = self._symmetrize(np.minimum, np.inf)

    def symmetrize_abs_max(self):
        acc = self.array.copy()
        for up, vp in self._op_index_maps():
            img = self.array[up, vp]
            acc = np.where(np.abs(img) > np.abs(acc), img, acc)
        self.array = acc

    # --- statistics ------------------------------------------------------
    def normalize(self):
        """Scale to zero mean and unit standard deviation (in place)."""
        self.array = (self.array - self.array.mean()) / self.array.std()

    def calculate_correlation(self, other):
        """Pearson correlation with another grid of the same shape."""
        return float(np.corrcoef(self.array.ravel(), np.asarray(other).ravel())[0, 1])


class ReciprocalComplexGrid(_GridBase):
    """
    Complex structure factors on a full FFT grid, modelled on
    ``gemmi.ReciprocalComplexGrid``. ``array[h % nu, k % nv]`` holds ``F(h, k)``.
    """

    _dtype = complex

    def __repr__(self):
        return f"<tessellography.ReciprocalComplexGrid({self.nu}, {self.nv})>"

    def get_value(self, h, k):
        return self.array[h % self.nu, k % self.nv]

    def get_value_or_zero(self, h, k):
        if 2 * abs(h) >= self.nu or 2 * abs(k) >= self.nv:
            return 0j
        return self.get_value(h, k)

    def to_hk(self):
        """Miller indices of every grid point, shape ``(nu, nv, 2)``, in ``[-n/2, n/2)``."""
        h = np.fft.fftfreq(self.nu, 1.0 / self.nu).round().astype(int)
        k = np.fft.fftfreq(self.nv, 1.0 / self.nv).round().astype(int)
        H, K = np.meshgrid(h, k, indexing="ij")
        return np.stack((H, K), -1)

    def prepare_asu_data(self, dmin=0.0, unblur=0.0, with_000=False, with_sys_abs=False):
        """
        Extract unique reflections as :class:`ComplexAsuData`.

        Parameters
        ----------
        dmin : float
            Resolution limit (0 for everything the grid holds).
        unblur : float
            B to remove, i.e. values are multiplied by ``exp(unblur s^2 / 4)``.
        """
        from .asudata import ComplexAsuData
        hk = self.to_hk().reshape(-1, 2)
        F = self.array.reshape(-1)
        keep = self.planegroup.reciprocal_asu().is_in(hk)
        if not with_000:
            keep &= np.any(hk != 0, axis=1)
        if not with_sys_abs:
            keep &= ~self.planegroup.operations().is_systematically_absent(hk)
        s2 = self.unit_cell.calculate_1_d2(hk)
        if dmin > 0:
            keep &= s2 <= 1.0 / dmin**2 + 1e-12
        # Nyquist indices have no partner of opposite sign on the grid
        keep &= (2 * np.abs(hk[:, 0]) < self.nu) & (2 * np.abs(hk[:, 1]) < self.nv)
        F = F * np.exp(unblur * s2 / 4.0)
        asu = ComplexAsuData(self.unit_cell, self.planegroup, hk[keep], F[keep])
        asu.ensure_sorted()
        return asu
