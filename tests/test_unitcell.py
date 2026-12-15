import numpy as np
import pytest
import tessellography as tg


def test_area_and_matrices():
    cell = tg.UnitCell(10, 12, 75)
    assert np.isclose(cell.area, 10 * 12 * np.sin(np.deg2rad(75)))
    assert np.allclose(cell.orth @ cell.frac, np.eye(2))
    f = np.array([[0.25, 0.5], [1.0, -0.3]])
    assert np.allclose(cell.fractionalize(cell.orthogonalize(f)), f)


def test_resolution_matches_geometry():
    """d(hk) is the spacing between lattice lines, computed independently."""
    cell = tg.UnitCell(10, 12, 75)
    for h in [(1, 0), (0, 1), (2, 3), (-1, 4)]:
        s = cell.B @ np.array(h, float)
        assert np.isclose(cell.calculate_d(h), 1 / np.linalg.norm(s))
    # d(10) is the height of the cell over the b edge
    assert np.isclose(cell.calculate_d([1, 0]), cell.area / cell.b)


def test_reciprocal_cell():
    cell = tg.UnitCell(10, 10, 120)
    r = cell.reciprocal()
    assert np.isclose(r.gamma, 60)
    assert np.isclose(r.a, 1 / (10 * np.sin(np.deg2rad(120))))
    assert r.reciprocal().approx(cell)


def test_generate_hk_complete():
    cell = tg.UnitCell(10, 12, 75)
    dmin = 1.5
    hk = cell.generate_hk(dmin)
    h, k = np.mgrid[-30:31, -30:31]
    allhk = np.column_stack((h.ravel(), k.ravel()))
    allhk = allhk[np.any(allhk != 0, 1)]
    want = allhk[cell.calculate_d(allhk) >= dmin]
    assert {tuple(x) for x in hk} == {tuple(x) for x in want}


def test_invalid():
    with pytest.raises(ValueError):
        tg.UnitCell(10, 10, 190)


def test_compatibility():
    assert tg.UnitCell(10, 10, 120).is_compatible_with_planegroup("p6mm")
    assert not tg.UnitCell(10, 11, 120).is_compatible_with_planegroup("p6mm")
    assert not tg.UnitCell(10, 11, 100).is_compatible_with_planegroup("p2mm")
    assert tg.UnitCell(10, 11, 100).is_compatible_with_planegroup("p2")
