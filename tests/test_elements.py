from fractions import Fraction as Fr
import numpy as np
import pytest
import tessellography as tg
from tessellography.symmetry import elements
from conftest import STANDARD_GROUPS

H = Fr(1, 2)

# Number of 2-, 3-, 4- and 6-fold points per cell, read off the ITA diagrams
ROTATION_COUNTS = {
    "p1": {}, "pm": {}, "pg": {}, "cm": {},
    "p2": {2: 4}, "p2mm": {2: 4}, "p2mg": {2: 4}, "p2gg": {2: 4}, "c2mm": {2: 8},
    "p4": {4: 2, 2: 2}, "p4mm": {4: 2, 2: 2}, "p4gm": {4: 2, 2: 2},
    "p3": {3: 3}, "p3m1": {3: 3}, "p31m": {3: 3},
    "p6": {6: 1, 3: 2, 2: 3}, "p6mm": {6: 1, 3: 2, 2: 3},
}

# (mirrors, glides) as sets of line equations
_P3M1 = ["x+y", "2x-y", "x-2y"]
_P31M = ["x", "y", "x-y"]
LINES = {
    "p1": ([], []), "p2": ([], []), "p4": ([], []), "p3": ([], []), "p6": ([], []),
    "pm": (["x=0", "x=1/2"], []),
    "p11m": (["y=0", "y=1/2"], []),
    "pg": ([], ["x=0", "x=1/2"]),
    "cm": (["x=0", "x=1/2"], ["x=1/4", "x=3/4"]),
    "p2mm": (["x=0", "x=1/2", "y=0", "y=1/2"], []),
    "p2mg": (["x=1/4", "x=3/4"], ["y=0", "y=1/2"]),
    "p2gg": ([], ["x=1/4", "x=3/4", "y=1/4", "y=3/4"]),
    "c2mm": (["x=0", "x=1/2", "y=0", "y=1/2"], ["x=1/4", "x=3/4", "y=1/4", "y=3/4"]),
    "p4mm": (["x=0", "x=1/2", "y=0", "y=1/2", "x-y=0", "x+y=0"], ["x-y=1/2", "x+y=1/2"]),
    "p4gm": (["x-y=1/2", "x+y=1/2"],
             ["x=1/4", "x=3/4", "y=1/4", "y=3/4", "x-y=0", "x+y=0"]),
    "p3m1": ([f"{l}=0" for l in _P3M1], [f"{l}=1/2" for l in _P3M1]),
    "p31m": ([f"{l}=0" for l in _P31M], [f"{l}=1/2" for l in _P31M]),
    "p6mm": ([f"{l}=0" for l in _P3M1 + _P31M], [f"{l}=1/2" for l in _P3M1 + _P31M]),
}


@pytest.mark.parametrize("name", STANDARD_GROUPS)
def test_rotation_point_counts(name):
    orders = [p.order for p in tg.PlaneGroup(name).rotation_points()]
    assert {n: orders.count(n) for n in set(orders)} == ROTATION_COUNTS[name]


def test_rotation_point_locations():
    points = {p.fract: p.order for p in tg.PlaneGroup("p4").rotation_points()}
    assert points == {(0, 0): 4, (H, H): 4, (H, 0): 2, (0, H): 2}
    points = {p.fract: p.order for p in tg.PlaneGroup("p6").rotation_points()}
    assert points == {(0, 0): 6, (Fr(1, 3), Fr(2, 3)): 3, (Fr(2, 3), Fr(1, 3)): 3,
                      (H, 0): 2, (0, H): 2, (H, H): 2}


@pytest.mark.parametrize("name", LINES)
def test_lines_match_ita(name):
    lines = tg.PlaneGroup(name).reflection_lines()
    mirrors, glides = LINES[name]
    assert {l.equation() for l in lines if l.is_mirror} == set(mirrors)
    assert {l.equation() for l in lines if l.is_glide} == set(glides)
    assert len(lines) == len(mirrors) + len(glides)


def test_line_operator_acts_as_described(planegroup):
    """The stored operator belongs to the group and shifts points on the line by the glide."""
    ops = set(planegroup.operations())
    for line in planegroup.reflection_lines():
        assert line.op.wrap() in ops
        assert np.dot(line.normal, line.direction) == 0
        assert np.dot(line.normal, line.glide) == 0
        for seg in line.segments():
            k = round(float(np.dot(line.normal, seg[0]) - float(line.offset)))
            assert np.allclose(seg @ line.normal, float(line.offset) + k)
            if k == 0:
                assert np.allclose(line.op.apply_to_xy(seg) - seg, np.array(line.glide, float))


def test_elements_are_permuted_by_the_group(planegroup):
    """Every operator maps the pattern of symmetry elements onto itself."""
    points = {p.fract: p.order for p in planegroup.rotation_points()}
    for op in planegroup.operations():
        t = [Fr(int(v), op.DEN) for v in op.tran]
        for x, n in points.items():
            image = tuple((sum(int(r) * c for r, c in zip(row, x)) + s) % 1
                          for row, s in zip(op.rot, t))
            assert points[image] == n


def test_search_range_is_sufficient(planegroup, monkeypatch):
    points, lines = planegroup.rotation_points(), planegroup.reflection_lines()
    monkeypatch.setattr(elements, "_SPAN", 6)
    assert planegroup.rotation_points() == points
    assert planegroup.reflection_lines() == lines


def test_segments():
    lines = {l.equation(): l for l in tg.PlaneGroup("p4mm").reflection_lines()}
    # A line on the cell edge is drawn on both edges
    assert np.allclose(sorted(lines["x=0"].segments()[:, 0, 0]), [0, 1])
    # x+y=0 and x+y=2 only touch corners, leaving the x+y=1 diagonal
    seg, = lines["x+y=0"].segments()
    assert np.allclose(seg, [[0, 1], [1, 0]])
    assert len(lines["x+y=1/2"].segments()) == 2
    assert len(lines["x=1/2"].segments(xlim=(-1, 2))) == 3
