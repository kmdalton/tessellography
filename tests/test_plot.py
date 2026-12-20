import matplotlib.pyplot as plt
import numpy as np
import pytest
import tessellography as tg
from tessellography import plot as tgp
from conftest import STANDARD_GROUPS, compatible_cell
from test_sf_fft import random_structure, asu_data


@pytest.fixture
def ax():
    fig, ax = plt.subplots()
    yield ax
    plt.close(fig)


def marker_points(ax):
    """Rotation-point markers drawn on ``ax``, as {marker id: number of points}."""
    return [len(l.get_xdata()) for l in ax.lines if l.get_linestyle() == "None"]


@pytest.mark.parametrize("name,counts", [
    ("p1", []), ("p2", [9]), ("p4", [4, 5]), ("p6", [5, 4, 2]),
])
def test_rotation_markers_include_cell_edges(ax, name, counts):
    tgp.plot_symmetry_elements(name, ax=ax)
    assert sorted(marker_points(ax)) == sorted(counts)


@pytest.mark.parametrize("name", STANDARD_GROUPS)
def test_symmetry_diagram_line_styles(ax, name):
    pg = tg.PlaneGroup(name)
    tgp.plot_symmetry_elements(pg, ax=ax, outline=False)
    drawn = [l for l in ax.lines if l.get_linestyle() != "None"]
    want = sum(len(l.segments()) for l in pg.reflection_lines())
    assert len(drawn) == want
    mirrors = sum(len(l.segments()) for l in pg.reflection_lines() if l.is_mirror)
    assert sum(l.get_linestyle() == "-" for l in drawn) == mirrors


def test_plot_structure_tiles(ax):
    st = random_structure("p4gm")
    pc = tgp.plot_structure(st, ax, nx=(-1, 2), ny=(0, 2))
    assert len(pc.get_offsets()) == len(st) * 8 * 6
    pc = tgp.plot_structure(st, ax, unit_cell=False)
    assert len(pc.get_offsets()) == len(st)


def test_plot_map_covers_cells(ax):
    st = random_structure("p2gg")
    m = asu_data(st, 2.0).transform_f_phi_to_map(sample_rate=2)
    tgp.plot_map(m, ax, nx=(0, 2), ny=(-1, 1))
    corners = st.cell.orthogonalize([[0, -1], [2, -1], [0, 1], [2, 1]])
    assert np.allclose(ax.dataLim.min, corners.min(0)) and np.allclose(ax.dataLim.max, corners.max(0))


def test_waves_sum_to_map():
    """Summing one wave per unique reflection, plus F(0,0)/A, gives the Fourier map."""
    st = random_structure("p2gg")
    data = asu_data(st, 2.0)
    m = data.transform_f_phi_to_map(sample_rate=2)
    F000 = tg.StructureFactorCalculator(st.cell).calculate_sf_from_small_structure(st, [0, 0])
    p1 = data.expand_to_p1()
    unique = p1.miller_array[:, 0] > 0
    unique |= (p1.miller_array[:, 0] == 0) & (p1.miller_array[:, 1] > 0)
    fract = m.fractional_coords()
    total = F000.real / st.cell.area + sum(
        tgp.wave(st.cell, h, F, fract) for h, F in zip(p1.miller_array[unique], p1.value_array[unique]))
    assert np.allclose(total, m.array + F000.real / st.cell.area)


@pytest.mark.parametrize("cells", [(0, 1), (0, 2)])
@pytest.mark.parametrize("hk,F", [([1, 0], 1.0), ([1, 0], np.exp(2.5j)), ([0, 1], np.exp(-1j)),
                                  ([1, 1], 1j), ([2, -1], 3 * np.exp(2j)), ([0, 3], -1j)])
def test_wave_arrow_spans_one_period_between_crests(ax, hk, F, cells):
    cell = tg.UnitCell(11, 7, 75)
    tgp.plot_wave(cell, hk, F, ax, nx=cells, ny=cells)
    arrow, = ax.patches
    start, end = arrow._posA_posB
    crest = 2 * abs(F) / cell.area
    for p in (start, end):
        assert np.isclose(tgp.wave(cell, hk, F, cell.fractionalize(p)), crest)
    assert np.isclose(np.linalg.norm(np.subtract(end, start)), cell.calculate_d(hk))
    # the whole arrow is in view, and so are the cells
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    for x, y in (start, end, *cell.orthogonalize([[c, d] for c in cells for d in cells])):
        assert x0 <= x <= x1 and y0 <= y <= y1


def test_wave_fills_the_view(ax):
    cell = tg.UnitCell(11, 7, 75)
    cs = tgp.plot_wave(cell, [2, 1], 1.0, ax)
    for path in cs.get_paths():
        if len(path.vertices):
            v = path.vertices
            assert v[:, 0].min() >= ax.get_xlim()[0] - 1e-9 and v[:, 1].max() <= ax.get_ylim()[1] + 1e-9
    lo = np.array([ax.get_xlim()[0], ax.get_ylim()[0]])
    hi = np.array([ax.get_xlim()[1], ax.get_ylim()[1]])
    xy = np.concatenate([p.vertices for p in cs.get_paths() if len(p.vertices)])
    assert np.allclose(xy.min(0), lo) and np.allclose(xy.max(0), hi)
    assert len(ax.lines) == 4   # the cell outline


@pytest.mark.parametrize("name", STANDARD_GROUPS)
def test_expand_to_p1(name):
    st = random_structure(name)
    data = asu_data(st, 2.0)
    p1 = data.expand_to_p1()
    hk = st.cell.generate_hk(2.0)
    want = hk[~st.planegroup.operations().is_systematically_absent(hk)]
    assert len(p1) == len(want) == st.planegroup.operations().multiplicity(data.miller_array).sum()
    F = tg.StructureFactorCalculator(st.cell).calculate_sf_from_small_structure(st, p1.miller_array)
    assert np.allclose(p1.value_array, F)


def test_plot_diffraction(ax):
    data = asu_data(random_structure("p31m"), 2.0)
    sc = tgp.plot_diffraction(data, ax)
    assert len(sc.get_offsets()) == len(data.expand_to_p1())
    assert sc.get_array().min() >= -180 and sc.get_array().max() <= 180
    tgp.plot_diffraction(data, ax, color="intensity")
    tgp.plot_diffraction(data, ax, color="w", anomalous=True)


@pytest.mark.parametrize("name", STANDARD_GROUPS)
def test_everything_draws(tmp_path, name):
    pg = tg.PlaneGroup(name)
    st = random_structure(name)
    data = asu_data(st, 2.0)
    fig, axs = plt.subplots(2, 3)
    tgp.plot_cell(st.cell, axs[0, 0], nx=(-1, 2))
    tgp.plot_structure(st, axs[0, 0])
    tgp.plot_symmetry_elements(pg, st.cell, axs[0, 1], nx=(-1, 1))
    for w in pg.wyckoff_positions():
        tgp.plot_wyckoff_position(w, st.cell, axs[0, 1])
    plt.colorbar(tgp.plot_map(data.transform_f_phi_to_map(sample_rate=2), axs[0, 2]))
    tgp.plot_wave(st.cell, data.miller_array[0], data.value_array[0], axs[1, 0])
    plt.colorbar(tgp.plot_diffraction(data, axs[1, 1]))
    fig.savefig(tmp_path / "all.png")
    plt.close(fig)
