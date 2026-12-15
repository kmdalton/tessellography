import numpy as np
import pytest
import tessellography as tg
from conftest import ALL_GROUPS, STANDARD_GROUPS, compatible_cell

# Position labels from ITA Vol. A
LABELS = {
    "p1": "1a", "p2": "2e 1d 1c 1b 1a", "pm": "2c 1b 1a", "pg": "2a", "cm": "4b 2a",
    "p2mm": "4i 2h 2g 2f 2e 1d 1c 1b 1a", "p2mg": "4d 2c 2b 2a", "p2gg": "4c 2b 2a",
    "c2mm": "8f 4e 4d 4c 2b 2a", "p4": "4d 2c 1b 1a", "p4mm": "8g 4f 4e 4d 2c 1b 1a",
    "p4gm": "8d 4c 2b 2a", "p3": "3d 1c 1b 1a", "p3m1": "6e 3d 1c 1b 1a",
    "p31m": "6d 3c 2b 1a", "p6": "6d 3c 2b 1a", "p6mm": "12f 6e 6d 3c 2b 1a",
}

XY = np.array([0.137, 0.291])


@pytest.mark.parametrize("name", STANDARD_GROUPS)
def test_labels(name):
    assert [w.label for w in tg.PlaneGroup(name).wyckoff_positions()] == LABELS[name].split()


def test_coordinates_match_ita():
    def coords(name, letter):
        w, = [w for w in tg.PlaneGroup(name).wyckoff_positions() if w.letter == letter]
        return {str(c) for c in w.coordinates}
    assert coords("p4gm", "c") == {"x,x+1/2", "-x,-x+1/2", "-x+1/2,x", "x+1/2,-x"}
    assert coords("p3m1", "d") == {"x,-x", "x,2x", "-2x,-x"}
    assert coords("p6mm", "c") == {"1/2,0", "0,1/2", "1/2,1/2"}
    assert coords("c2mm", "c") == {"1/4,1/4", "3/4,1/4", "1/4,3/4", "3/4,3/4"}


def test_orbit_stabiliser(planegroup):
    for w in planegroup.wyckoff_positions():
        assert w.multiplicity * len(w.site_symmetry_ops()) == planegroup.order()


def test_site_symmetry_symbol(planegroup):
    """The tabulated symbol has the rotation order and mirrors of the actual stabiliser."""
    for w in planegroup.wyckoff_positions():
        ops = w.site_symmetry_ops()
        x = w.representative.apply_to_xy(XY)
        for op in ops:
            assert np.allclose(op.apply_to_xy(x), x)
        symbol = w.site_symmetry.replace(".", "")
        rotation = int(symbol[0]) if symbol[0].isdigit() else 1
        assert sum(op.det_rot() > 0 for op in ops) == rotation
        assert sum(op.det_rot() < 0 for op in ops) == (rotation if "m" in symbol else 0)


@pytest.mark.parametrize("name", ALL_GROUPS)
def test_agrees_with_structure_expansion(name):
    pg = tg.PlaneGroup(name)
    for w in pg.wyckoff_positions():
        st = tg.Structure(compatible_cell(pg), pg)
        st.add_site(w.representative.apply_to_xy(XY))
        want = [s.fract for s in st.get_all_unit_cell_sites()]
        got = w.positions(XY)
        assert len(got) == len(want) == w.multiplicity
        for f in want:
            assert st.cell.distance(got, f).min() < 1e-6


def test_special_positions_cover_all_elements(planegroup):
    """Each rotation point and mirror line belongs to exactly one tabulated position."""
    ws = planegroup.wyckoff_positions()
    fixed = [tuple(np.round(p, 6) % 1) for w in ws if w.degrees_of_freedom == 0 for p in w.positions()]
    points = [tuple(np.round(np.array(p.fract, float), 6) % 1) for p in planegroup.rotation_points()]
    assert sorted(fixed) == sorted(points)

    mirrors = [(l.normal, l.offset) for l in planegroup.reflection_lines() if l.is_mirror]
    found = set()
    for w in ws:
        if w.degrees_of_freedom != 1:
            continue
        mine = {(n, c) for n, c in mirrors for p in w.positions(XY)
                if abs((np.dot(n, p) - float(c) + 0.5) % 1 - 0.5) < 1e-9}
        assert mine and not mine & found
        found |= mine
    assert found == set(mirrors)
