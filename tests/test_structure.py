import os
import numpy as np
import pytest
import tessellography as tg
from conftest import STANDARD_GROUPS, compatible_cell

HERE = os.path.dirname(__file__)
PDB = os.path.join(HERE, "..", "examples", "fft", "serotonin.pdb")


def test_element():
    c = tg.Element("c")
    assert c.Z == 6 and c.name == "C"
    assert tg.Element(8) == "O"
    assert np.isclose(c.f0(0.0), 6.0, atol=0.01)
    assert c.f0(0.5) < c.f0(0.1)
    with pytest.raises(ValueError):
        tg.Element("Xx")


@pytest.mark.parametrize("name", STANDARD_GROUPS)
def test_general_position_multiplicity(name):
    pg = tg.PlaneGroup(name)
    st = tg.Structure(compatible_cell(pg), pg)
    st.add_site([0.37, 0.11])
    assert len(st.get_all_unit_cell_sites()) == pg.order()


@pytest.mark.parametrize("name,xy,mult", [
    ("p2", [0.5, 0.5], 1),
    ("pm", [0.0, 0.3], 1),
    ("p2mm", [0.0, 0.3], 2),
    ("p4", [0.5, 0.0], 2),
    ("p6mm", [1 / 3, 2 / 3], 2),
    ("p6mm", [0.5, 0.0], 3),
    ("c2mm", [0.25, 0.25], 4),
])
def test_special_positions(name, xy, mult):
    pg = tg.PlaneGroup(name)
    st = tg.Structure(compatible_cell(pg), pg)
    s = st.add_site(xy)
    assert st.site_multiplicity(s) == mult


def test_structure_io_roundtrip(tmp_path):
    st = tg.Structure.from_arrays([[0.1, 0.2], [0.3, 0.4]], ["C", "N"], cell=(10, 12, 90),
                                  planegroup="p2gg", b_iso=[2.0, 3.0], name="test")
    path = tmp_path / "st.txt"
    tg.write_structure(st, path)
    st2 = tg.read_structure(path)
    assert st2.name == "test" and st2.planegroup == "p2gg" and st2.cell == st.cell
    assert np.allclose(st2.fract, st.fract)
    assert st2.elements == ["C", "N"]


@pytest.mark.parametrize("method", ["pca"])
def test_from_pdb(method):
    st = tg.Structure.from_pdb(PDB, method=method, gamma=75.0)
    assert len(st) == 13
    assert set(st.elements) == {"C", "N", "O"}
    assert np.all((st.fract > 0) & (st.fract < 1))
