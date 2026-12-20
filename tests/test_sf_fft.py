import numpy as np
import pytest
import tessellography as tg
from conftest import STANDARD_GROUPS, compatible_cell


def random_structure(pg, n=3, seed=0, b=4.0):
    """Random atoms on general positions (away from symmetry elements)."""
    rng = np.random.default_rng(seed)
    pg = tg.PlaneGroup(pg)
    st = tg.Structure(compatible_cell(pg), pg)
    while len(st) < n:
        site = tg.Site(rng.random(2), ["C", "N", "O"][len(st)], b_iso=b)
        if st.site_multiplicity(site, tol=1.0) == pg.order():
            st.sites.append(site)
    return st


def asu_data(st, dmin):
    """Direct-summation structure factors for the unique reflections."""
    hk = st.cell.generate_hk(dmin)
    pg = st.planegroup
    hk = hk[pg.reciprocal_asu().is_in(hk) & ~pg.operations().is_systematically_absent(hk)]
    F = tg.StructureFactorCalculator(st.cell).calculate_sf_from_small_structure(st, hk)
    return tg.ComplexAsuData(st.cell, pg, hk, F)


def test_f000_is_electron_count():
    st = random_structure("p2gg")
    F = tg.StructureFactorCalculator(st.cell).calculate_sf_from_small_structure(st, [0, 0])
    assert np.isclose(F.real, 4 * (6 + 7 + 8), atol=0.05)


@pytest.mark.parametrize("name", STANDARD_GROUPS)
def test_fft_matches_direct_summation(name):
    """Expanding ASU data onto a grid and FFTing reproduces direct Fourier synthesis."""
    st = random_structure(name)
    m = asu_data(st, 1.5).transform_f_phi_to_map(sample_rate=3)
    hk_all = st.cell.generate_hk(1.5)
    F_all = tg.StructureFactorCalculator(st.cell).calculate_sf_from_small_structure(st, hk_all)
    fr = m.fractional_coords().reshape(-1, 2)[::37]
    rho = (F_all[:, None] * np.exp(-2j * np.pi * hk_all @ fr.T)).sum(0).real / st.cell.area
    assert np.allclose(m.array.reshape(-1)[::37], rho, atol=1e-8)


@pytest.mark.parametrize("name", STANDARD_GROUPS)
def test_map_symmetry(name):
    st = random_structure(name)
    m = asu_data(st, 1.5).transform_f_phi_to_map(sample_rate=3)
    sym = m.clone()
    sym.symmetrize_avg()
    assert np.allclose(sym.array, m.array, atol=1e-8)


@pytest.mark.parametrize("name", STANDARD_GROUPS)
def test_map_to_f_roundtrip(name):
    st = random_structure(name)
    data = asu_data(st, 1.5)
    m = data.transform_f_phi_to_map(sample_rate=3)
    back = tg.transform_map_to_f_phi(m).prepare_asu_data(dmin=1.5)
    assert np.array_equal(back.miller_array, data.miller_array)
    assert np.allclose(back.value_array, data.value_array, atol=1e-8)


@pytest.mark.parametrize("name", STANDARD_GROUPS)
def test_ensure_asu(name):
    """Scrambling indices to arbitrary symmetry mates and mapping back recovers the data."""
    st = random_structure(name)
    data = asu_data(st, 2.0)
    rng = np.random.default_rng(1)
    calc = tg.StructureFactorCalculator(st.cell)
    ops = st.planegroup.operations()
    idx = rng.integers(0, ops.point_group_order(), len(data))
    sign = rng.choice([-1, 1], len(data))
    hk = sign[:, None] * ops.apply_to_hk(data.miller_array)[idx, np.arange(len(data))]
    scrambled = tg.ComplexAsuData(st.cell, st.planegroup, hk, calc.calculate_sf_from_small_structure(st, hk))
    scrambled.ensure_asu()
    scrambled.ensure_sorted()
    assert np.array_equal(scrambled.miller_array, data.miller_array)
    assert np.allclose(scrambled.value_array, data.value_array)


def test_density_calculator_integrates_to_electron_count():
    st = random_structure("p4gm")
    dc = tg.DensityCalculator()
    dc.d_min = 0.5
    dc.put_model_density_on_grid(st)
    assert np.isclose(dc.grid.array.mean() * st.cell.area, 8 * 21, rtol=1e-3)


@pytest.mark.parametrize("blur", [0.0, 10.0])
def test_density_calculator_transform_matches_sf(blur):
    st = random_structure("p3m1", b=6.0)
    dc = tg.DensityCalculator()
    dc.d_min = 0.4
    dc.blur = blur
    dc.put_model_density_on_grid(st)
    got = tg.transform_map_to_f_phi(dc.grid).prepare_asu_data(dmin=2.0, unblur=dc.blur)
    want = asu_data(st, 2.0)
    assert np.array_equal(got.miller_array, want.miller_array)
    assert np.allclose(got.value_array, want.value_array, rtol=1e-3, atol=1e-2)


def test_zero_b_needs_blur():
    st = random_structure("p2", b=0.0)
    dc = tg.DensityCalculator()
    with pytest.raises(ValueError):
        dc.put_model_density_on_grid(st)
    dc.set_suitable_blur(st)
    dc.put_model_density_on_grid(st)


@pytest.mark.parametrize("name", STANDARD_GROUPS)
def test_grid_sizes_respect_symmetry(name):
    pg = tg.PlaneGroup(name)
    st = tg.Structure(compatible_cell(pg), pg)
    g = tg.FloatGrid()
    g.setup_from(st, 0.43)
    fu, fv = pg.operations().find_grid_factors()
    assert g.nu % fu == 0 and g.nv % fv == 0
    assert max(g.spacing) <= 0.43
    if pg.operations().requires_square_grid():
        assert g.nu == g.nv
