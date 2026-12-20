"""
Reflection data in the reciprocal ASU, modelled on ``gemmi.ComplexAsuData``.
"""
import numpy as np
from .unitcell import UnitCell
from .symmetry import PlaneGroup


class ComplexAsuData:
    """
    Complex structure factors for unique reflections.

    Parameters
    ----------
    unit_cell : UnitCell
    planegroup : PlaneGroup or str
    miller_array : (n, 2) int array
    value_array : (n,) complex array
    """

    def __init__(self, unit_cell, planegroup, miller_array, value_array):
        self.unit_cell = unit_cell if isinstance(unit_cell, UnitCell) else UnitCell(*unit_cell)
        self.planegroup = PlaneGroup(planegroup)
        self.miller_array = np.asarray(miller_array, dtype=int).reshape(-1, 2)
        self.value_array = np.asarray(value_array, dtype=complex).reshape(-1)
        if len(self.miller_array) != len(self.value_array):
            raise ValueError("miller_array and value_array lengths differ")

    def __repr__(self):
        return f"<tessellography.ComplexAsuData with {len(self)} reflections>"

    def __len__(self):
        return len(self.value_array)

    def copy(self):
        return ComplexAsuData(self.unit_cell, self.planegroup,
                              self.miller_array.copy(), self.value_array.copy())

    def make_1_d2_array(self):
        return self.unit_cell.calculate_1_d2(self.miller_array)

    def make_d_array(self):
        return self.unit_cell.calculate_d(self.miller_array)

    def ensure_sorted(self):
        order = np.lexsort((self.miller_array[:, 1], self.miller_array[:, 0]))
        self.miller_array = self.miller_array[order]
        self.value_array = self.value_array[order]

    def ensure_asu(self):
        """Map every reflection into the reciprocal ASU, adjusting phases."""
        asu = self.planegroup.reciprocal_asu()
        ops = self.planegroup.operations()
        hk_asu, isym = asu.to_asu(self.miller_array)
        op_idx = (isym - 1) // 2
        shift = ops.phase_shifts(self.miller_array)[op_idx, np.arange(len(self))]
        F = self.value_array * np.exp(1j * shift)      # F(hR) = F(h) exp(-2 pi i h.t)
        F = np.where(isym % 2 == 0, np.conj(F), F)     # Friedel mate
        self.miller_array, self.value_array = hk_asu, F

    def calculate_correlation(self, other):
        """Correlation of complex values with another dataset over common reflections."""
        a = {tuple(h): v for h, v in zip(self.miller_array, self.value_array)}
        pairs = [(a[tuple(h)], v) for h, v in zip(other.miller_array, other.value_array) if tuple(h) in a]
        x, y = np.array(pairs).T
        x, y = x - x.mean(), y - y.mean()
        return float((np.vdot(x, y) / np.sqrt(np.vdot(x, x).real * np.vdot(y, y).real)).real)

    # --- grids and maps --------------------------------------------------
    def get_size_for_hk(self, min_size=(0, 0), sample_rate=0.0):
        """
        Grid size large enough for these indices (all symmetry mates included),
        at least ``min_size``, with spacing at most ``dmin / sample_rate`` if given.
        """
        from .grid import _symmetry_compatible_size
        equiv = self.planegroup.operations().apply_to_hk(self.miller_array)
        hmax, kmax = np.abs(equiv).reshape(-1, 2).max(0) if len(self) else (0, 0)
        size = [max(2 * hmax + 1, min_size[0]), max(2 * kmax + 1, min_size[1])]
        if sample_rate > 0 and len(self):
            dmin = self.make_d_array().min()
            cell = self.unit_cell
            heights = (cell.area / cell.b, cell.area / cell.a)
            size = [max(n, int(np.ceil(sample_rate * h / dmin))) for n, h in zip(size, heights)]
        return _symmetry_compatible_size(size, self.planegroup)

    def _expand(self, friedel=True):
        """Every symmetry mate (and Friedel mate), duplicates included."""
        ops = self.planegroup.operations()
        equiv = ops.apply_to_hk(self.miller_array)                    # (o, n, 2)
        Fe = self.value_array[None] * np.exp(1j * ops.phase_shifts(self.miller_array))
        if friedel:
            equiv, Fe = np.concatenate((equiv, -equiv)), np.concatenate((Fe, np.conj(Fe)))
        return equiv.reshape(-1, 2), Fe.reshape(-1)

    def expand_to_p1(self, friedel=True):
        """
        A P1 copy holding every symmetry-equivalent reflection, and with
        ``friedel`` every Friedel mate, each index once.
        """
        hk, F = self._expand(friedel)
        _, first = np.unique(hk, axis=0, return_index=True)
        out = ComplexAsuData(self.unit_cell, "p1", hk[first], F[first])
        out.ensure_sorted()
        return out

    def get_f_phi_on_grid(self, size):
        """Expand by symmetry and Friedel's law onto a :class:`ReciprocalComplexGrid`."""
        from .grid import ReciprocalComplexGrid
        nu, nv = size
        all_hk, all_F = self._expand()
        if np.any(2 * np.abs(all_hk) >= [nu, nv]):
            raise ValueError(f"Grid {size} is too small for these reflections")
        grid = ReciprocalComplexGrid(np.zeros((nu, nv), complex), self.unit_cell, self.planegroup)
        grid.array[all_hk[:, 0] % nu, all_hk[:, 1] % nv] = all_F
        return grid

    def transform_f_phi_to_map(self, min_size=(0, 0), sample_rate=0.0, exact_size=(0, 0)):
        """Fourier synthesis straight to a :class:`FloatGrid` (electrons / A^2)."""
        from .fourier import transform_f_phi_grid_to_map
        size = tuple(exact_size) if exact_size[0] > 0 else self.get_size_for_hk(min_size, sample_rate)
        return transform_f_phi_grid_to_map(self.get_f_phi_on_grid(size))
