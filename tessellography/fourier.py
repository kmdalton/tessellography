"""
Fourier transforms between structure factors and maps.

Conventions:

    F(h)   = integral rho(x) exp(+2 pi i h.x) dA
    rho(x) = (1/A) sum_h F(h) exp(-2 pi i h.x)

where ``A`` is the cell area, so maps are in electrons per square Angstrom.
"""
import numpy as np
from .grid import FloatGrid, ReciprocalComplexGrid


def transform_f_phi_grid_to_map(grid):
    """:class:`ReciprocalComplexGrid` -> :class:`FloatGrid`."""
    rho = np.fft.fft2(grid.array) / grid.unit_cell.area
    return FloatGrid(rho.real, grid.unit_cell, grid.planegroup)


def transform_map_to_f_phi(grid):
    """:class:`FloatGrid` -> :class:`ReciprocalComplexGrid`."""
    F = np.fft.ifft2(grid.array) * grid.unit_cell.area
    return ReciprocalComplexGrid(F, grid.unit_cell, grid.planegroup)
