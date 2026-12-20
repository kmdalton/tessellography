import numpy as np
import pytest
import tessellography as tg
from tessellography.symmetry.tables import PLANE_GROUPS
from conftest import ALL_GROUPS, STANDARD_GROUPS, hk_grid, compatible_cell

EXPECTED_ORDER = {
    "p1": 1, "p2": 2, "pm": 2, "pg": 2, "cm": 4, "p2mm": 4, "p2mg": 4, "p2gg": 4,
    "c2mm": 8, "p4": 4, "p4mm": 8, "p4gm": 8, "p3": 3, "p3m1": 6, "p31m": 6,
    "p6": 6, "p6mm": 12,
}


def test_seventeen_groups():
    assert len(STANDARD_GROUPS) == 17
    assert [tg.find_planegroup_by_number(n).number for n in range(1, 18)] == list(range(1, 18))
    assert {tg.PlaneGroup(n).hm for n in range(1, 18)} == set(EXPECTED_ORDER)


@pytest.mark.parametrize("name", STANDARD_GROUPS)
def test_order(name):
    assert tg.PlaneGroup(name).order() == EXPECTED_ORDER[name]


def test_closure(planegroup):
    """The tabulated ITA general positions form a group modulo lattice translations."""
    ops = set(planegroup.operations())
    for a in ops:
        for b in ops:
            assert (a * b).wrap() in ops
        assert a.inverse().wrap() in ops


def test_tables_match_generator_closure(planegroup):
    entry = planegroup._entry
    from_gens = tg.GroupOps.from_generators(entry.ops[1:], entry.centring)
    assert set(from_gens) == set(planegroup.operations())


def test_metric_preserved(planegroup):
    """Every rotation part is an isometry of a compatible cell."""
    a, b, gamma = compatible_cell(planegroup)
    g = np.deg2rad(gamma)
    G = np.array([[a * a, a * b * np.cos(g)], [a * b * np.cos(g), b * b]])
    for op in planegroup.operations():
        assert np.allclose(op.rot.T @ G @ op.rot, G)


@pytest.mark.parametrize("name,alias", [
    ("p2mm", "pmm"), ("p2mm", "p 2 m m"), ("p2gg", "pgg"), ("c2mm", "cmm"),
    ("p4mm", "p4m"), ("p4gm", "p4g"), ("p6mm", "p6m"), ("pm", "p1m1"), ("pg", "P1g1"),
])
def test_aliases(name, alias):
    assert tg.find_planegroup_by_name(alias) == tg.PlaneGroup(name)


def test_unknown():
    assert tg.find_planegroup_by_name("p5") is None
    with pytest.raises(ValueError):
        tg.PlaneGroup("P 21 21 21")


def test_find_by_ops(planegroup):
    assert tg.find_planegroup_by_ops(planegroup.operations()) == planegroup


NONSYMMORPHIC = {"pg", "p11g", "p2mg", "p2gm", "p2gg", "p4gm"}
SOHNCKE = {"p1", "p2", "p4", "p3", "p6"}


def test_symmorphic(planegroup):
    assert planegroup.is_symmorphic() == (planegroup.hm not in NONSYMMORPHIC)


def test_sohncke(planegroup):
    assert planegroup.is_sohncke() == (planegroup.hm in SOHNCKE)


# --- reflection properties -------------------------------------------------

def hand_absent(name, h, k):
    """Textbook reflection conditions (ITA Vol. A) as an independent oracle."""
    rules = {
        "pg": (h == 0) & (k % 2 != 0),
        "p11g": (k == 0) & (h % 2 != 0),
        "cm": (h + k) % 2 != 0,
        "c11m": (h + k) % 2 != 0,
        "p2mg": (k == 0) & (h % 2 != 0),
        "p2gm": (h == 0) & (k % 2 != 0),
        "p2gg": ((k == 0) & (h % 2 != 0)) | ((h == 0) & (k % 2 != 0)),
        "c2mm": (h + k) % 2 != 0,
        "p4gm": ((k == 0) & (h % 2 != 0)) | ((h == 0) & (k % 2 != 0)),
    }
    return rules.get(name, np.zeros_like(h, dtype=bool))


def test_absences_match_tables(planegroup):
    hk = hk_grid()
    got = planegroup.operations().is_systematically_absent(hk)
    want = hand_absent(planegroup.hm, hk[:, 0], hk[:, 1])
    assert np.array_equal(got, want)


def _structure_factors(planegroup, hk, n_atoms=4, seed=1):
    """Direct-summation F for random point atoms expanded by the full group."""
    rng = np.random.default_rng(seed)
    xy = rng.random((n_atoms, 2))
    allxy = np.concatenate([op.apply_to_xy(xy) for op in planegroup.operations()])
    return np.exp(2j * np.pi * hk @ allxy.T).sum(-1)


def test_absences_from_structure_factors(planegroup):
    hk = hk_grid(6)
    F = _structure_factors(planegroup, hk)
    absent = planegroup.operations().is_systematically_absent(hk)
    assert np.allclose(F[absent], 0.0, atol=1e-9)
    assert np.all(np.abs(F[~absent]) > 1e-9)


def test_centric_phases(planegroup):
    hk = hk_grid(6)
    ops = planegroup.operations()
    F = _structure_factors(planegroup, hk)
    centric = ops.is_reflection_centric(hk)
    absent = ops.is_systematically_absent(hk)
    restr = ops.centric_phase_restriction(hk)
    sel = centric & ~absent
    phase = np.mod(np.angle(F[sel]), np.pi)
    d = np.abs(np.angle(np.exp(2j * (phase - restr[sel])))) / 2
    assert np.all(d < 1e-6)
    assert np.all(np.isnan(restr[~centric]))
    if ops.is_centrosymmetric():
        assert centric.all()


def test_equivalents_have_equal_amplitudes(planegroup):
    hk = hk_grid(5)
    ops = planegroup.operations()
    F = _structure_factors(planegroup, hk)
    lookup = {tuple(h): f for h, f in zip(hk, F)}
    for h, f in zip(hk, F):
        for e in ops.apply_to_hk(h):
            if tuple(e) in lookup:
                assert np.isclose(abs(lookup[tuple(e)]), abs(f))


def test_epsilon(planegroup):
    ops = planegroup.operations()
    assert ops.epsilon_factor_without_centering([0, 0]) == ops.point_group_order()
    hk = hk_grid()
    eps = ops.epsilon_factor_without_centering(hk)
    mult = ops.multiplicity(hk, anomalous=True)
    # orbit-stabiliser theorem
    assert np.all(eps * mult == ops.point_group_order())


# --- reciprocal ASU --------------------------------------------------------

def test_asu_unique_representative(planegroup):
    asu = planegroup.reciprocal_asu()
    ops = planegroup.operations()
    hk = hk_grid(9)
    hk_asu, isym = asu.to_asu(hk)
    assert asu.is_in(hk_asu).all()
    # Each orbit (point group + Friedel) contains exactly one ASU member
    for h in hk:
        e = ops.apply_to_hk(h)
        orbit = {tuple(x) for x in np.concatenate((e, -e))}
        assert sum(asu.is_in(np.array(o)) for o in orbit) == 1
    # Round trip
    assert np.array_equal(asu.from_asu(hk_asu, isym), hk)


def test_asu_idempotent(planegroup):
    asu = planegroup.reciprocal_asu()
    hk_asu, _ = asu.to_asu(hk_grid())
    again, isym = asu.to_asu(hk_asu)
    assert np.array_equal(again, hk_asu)
    assert np.all(isym == 1)
