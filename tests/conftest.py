import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
import tessellography as tg

ALL_GROUPS = [pg.hm for pg in tg.planegroup_table()]
STANDARD_GROUPS = [pg.hm for pg in tg.planegroup_table(standard_only=True)]


@pytest.fixture(params=ALL_GROUPS)
def planegroup(request):
    return tg.PlaneGroup(request.param)


def hk_grid(n=8):
    h, k = np.mgrid[-n:n + 1, -n:n + 1]
    return np.column_stack((h.ravel(), k.ravel()))


def compatible_cell(pg, rng=None):
    """(a, b, gamma) satisfying the plane group's lattice constraints."""
    lattice = pg.lattice
    if lattice == "oblique":
        return 10.0, 13.0, 103.0
    if lattice == "rectangular":
        return 10.0, 13.0, 90.0
    if lattice == "square":
        return 10.0, 10.0, 90.0
    return 10.0, 10.0, 120.0
