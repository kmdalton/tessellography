"""
Each plane group is isomorphic to a 3D space group whose operators all fix z.
Compare operators and hk0 reflection properties against gemmi.
"""
import numpy as np
import pytest
import tessellography as tg
from conftest import hk_grid

gemmi = pytest.importorskip("gemmi")

ANALOGUES = {
    "p1": "P 1", "p2": "P 1 1 2", "pm": "P m 1 1", "pg": "P b 1 1", "cm": "C m 1 1",
    "p2mm": "P m m 2", "p2mg": "P m a 2", "p2gg": "P b a 2", "c2mm": "C m m 2",
    "p4": "P 4", "p4mm": "P 4 m m", "p4gm": "P 4 b m", "p3": "P 3",
    "p3m1": "P 3 m 1", "p31m": "P 3 1 m", "p6": "P 6", "p6mm": "P 6 m m",
}


def _xy_pair(op3):
    x, y, z = op3.wrap().triplet().split(",")
    assert z == "z"
    return f"{x},{y}"


@pytest.mark.parametrize("name", ANALOGUES)
def test_operators(name):
    sg = gemmi.find_spacegroup_by_name(ANALOGUES[name])
    theirs = {tg.Op(_xy_pair(op)) for op in sg.operations()}
    ours = set(tg.PlaneGroup(name).operations())
    assert ours == theirs


@pytest.mark.parametrize("name", ANALOGUES)
def test_reflection_properties(name):
    sg = gemmi.find_spacegroup_by_name(ANALOGUES[name])
    gops = sg.operations()
    ops = tg.PlaneGroup(name).operations()
    for h in hk_grid(7):
        hkl = [int(h[0]), int(h[1]), 0]
        assert ops.is_systematically_absent(h) == gops.is_systematically_absent(hkl)
        # gemmi's 3D centricity in the hk0 zone differs (z -> -z isn't present), so compare
        # epsilon and orbit membership instead
        assert ops.epsilon_factor(h) == gops.epsilon_factor(hkl)
        ours = {tuple(x) for x in ops.apply_to_hk(h)}
        theirs = {tuple(op.apply_to_hkl(hkl))[:2] for op in gops.sym_ops}
        assert ours == theirs


@pytest.mark.parametrize("name", ANALOGUES)
def test_phase_shifts(name):
    sg = gemmi.find_spacegroup_by_name(ANALOGUES[name])
    gops = sg.operations()
    ops = tg.PlaneGroup(name).operations()
    for h in hk_grid(4):
        hkl = [int(h[0]), int(h[1]), 0]
        for op in ops:
            # find the gemmi op with the same linear part and translation
            g = gemmi.Op(f"{op.pair()},z")
            assert np.isclose(np.exp(1j * op.phase_shift(h)), np.exp(1j * g.phase_shift(hkl)))
