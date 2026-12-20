"""
Structure-factor and electron-density calculation, modelled on gemmi's
``StructureFactorCalculatorX`` and ``DensityCalculatorX``.
"""
import numpy as np
from .grid import FloatGrid


class StructureFactorCalculator:
    """
    Direct-summation structure factors ``F(h) = sum_j f_j(s) exp(2 pi i h.x_j)``.

    Parameters
    ----------
    cell : UnitCell
    anomalous : bool
        Include f' + i f'' (tabulated at Cu K-alpha or set per site).
    """

    def __init__(self, cell, anomalous=False):
        self.cell = cell
        self.anomalous = anomalous

    def site_scattering_factors(self, site, s2):
        """``occ * (f0 + f' + i f'') * exp(-B s^2/4)`` for one site at ``s2 = 1/d^2``."""
        f = site.element.f0(s2).astype(complex)
        if self.anomalous:
            fp, fpp = site.anomalous()
            f = f + fp + 1j * fpp
        return site.occ * f * np.exp(-site.b_iso * s2 / 4.0)

    def calculate_sf_from_small_structure(self, structure, hk):
        """
        Complex structure factor(s) for ``hk``.

        Unlike gemmi, which takes one index at a time, ``hk`` may be a single
        ``(2,)`` index or an ``(n, 2)`` array.
        """
        hk = np.asarray(hk)
        single = hk.ndim == 1
        hk2 = np.atleast_2d(hk)
        s2 = self.cell.calculate_1_d2(hk2)
        F = np.zeros(hk2.shape[0], dtype=complex)
        for site in structure.get_all_unit_cell_sites():
            F += self.site_scattering_factors(site, s2) * np.exp(2j * np.pi * hk2 @ site.fract)
        return F[0] if single else F


class DensityCalculator:
    """
    Electron density of a structure from real-space Gaussians, modelled on
    ``gemmi.DensityCalculatorX``.

    Typical use::

        dc = tg.DensityCalculator()
        dc.d_min = 1.5
        dc.put_model_density_on_grid(st)
        asu_data = tg.transform_map_to_f_phi(dc.grid).prepare_asu_data(dmin=dc.d_min, unblur=dc.blur)

    Attributes
    ----------
    d_min : float
        Target resolution; the grid spacing is ``d_min / (2 * rate)``.
    rate : float
        Oversampling relative to Nyquist.
    blur : float
        B added to every atom (compensate later with ``unblur``). Atoms with
        B = 0 have a delta-function term, so a positive ``blur`` or B is
        needed; :meth:`set_suitable_blur` picks one.
    cutoff : float
        Relative density below which Gaussians are truncated.
    grid : FloatGrid
    """

    def __init__(self):
        self.d_min = 1.0
        self.rate = 1.5
        self.blur = 0.0
        self.cutoff = 1e-5
        self.grid = FloatGrid()

    def set_grid_cell_and_planegroup(self, structure):
        self.grid.set_unit_cell(structure.cell)
        self.grid.planegroup = structure.planegroup

    def initialize_grid(self):
        """Size and zero the grid from ``d_min`` and ``rate``."""
        self.grid.set_size_from_spacing(self.d_min / (2 * self.rate))

    def set_suitable_blur(self, structure):
        """Smallest blur keeping the narrowest Gaussian at least one grid spacing wide."""
        spacing = self.d_min / (2 * self.rate)
        min_b = min(s.b_iso for s in structure.sites)
        self.blur = max(0.0, 8 * np.pi**2 * spacing**2 - min_b)

    def reciprocal_space_multiplier(self, inv_d2):
        """Factor that undoes the blur: ``exp(blur s^2 / 4)``."""
        return np.exp(self.blur * np.asarray(inv_d2) / 4.0)

    def add_atom_density_to_grid(self, site):
        cell = self.grid.unit_cell
        amps, widths = site.element.density_gaussians(site.b_iso + self.blur)
        if np.any(widths <= 0):
            raise ValueError(f"{site} has a zero-width Gaussian; set dc.blur > 0 "
                             "(e.g. dc.set_suitable_blur(st)) or give atoms B > 0")
        heights = np.array([cell.area / cell.b, cell.area / cell.a])
        rmax = np.sqrt(widths.max() * np.log(1.0 / self.cutoff) / (4 * np.pi**2))
        nimg = np.ceil(rmax / heights).astype(int)
        d = self.grid.fractional_coords().reshape(-1, 2) - site.fract
        d -= np.round(d)
        rho = np.zeros(d.shape[0])
        for i in range(-nimg[0], nimg[0] + 1):
            for j in range(-nimg[1], nimg[1] + 1):
                r2 = np.sum(cell.orthogonalize(d + [i, j]) ** 2, axis=-1)
                rho += np.sum(amps * np.exp(-4 * np.pi**2 * r2[:, None] / widths), axis=-1)
        self.grid.array += site.occ * rho.reshape(self.grid.shape)

    def add_model_density_to_grid(self, structure):
        for site in structure.get_all_unit_cell_sites():
            self.add_atom_density_to_grid(site)

    def put_model_density_on_grid(self, structure):
        """Set up the grid from ``structure`` and fill it with the model density."""
        self.set_grid_cell_and_planegroup(structure)
        self.initialize_grid()
        self.add_model_density_to_grid(structure)
