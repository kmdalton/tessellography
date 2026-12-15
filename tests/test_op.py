import numpy as np
import pytest
from tessellography import Op


@pytest.mark.parametrize("pair,rot,tran", [
    ("x,y", [[1, 0], [0, 1]], [0, 0]),
    ("-y,x-y", [[0, -1], [1, -1]], [0, 0]),
    ("-x+1/2,y+1/2", [[-1, 0], [0, 1]], [6, 6]),
    ("1/2 - x, 0.5+y", [[-1, 0], [0, 1]], [6, 6]),
    ("X+1/3,Y+2/3", [[1, 0], [0, 1]], [4, 8]),
    ("x-1/4,-y", [[1, 0], [0, -1]], [-3, 0]),
])
def test_parse(pair, rot, tran):
    op = Op(pair)
    assert np.array_equal(op.rot, rot)
    assert np.array_equal(op.tran, tran)


@pytest.mark.parametrize("pair", ["x,y", "-y,x-y", "-x+y,-x", "-x+1/2,y+1/2", "y+1/2,x+1/2", "x-y,x"])
def test_pair_roundtrip(pair):
    assert Op(pair).pair() == pair
    assert Op(Op(pair).pair()) == Op(pair)


@pytest.mark.parametrize("bad", ["x", "x,y,z", "x+q,y", "x/2,y", "x+1/5,y", "x,"])
def test_parse_errors(bad):
    with pytest.raises(ValueError):
        Op(bad)


def test_combine_and_inverse():
    a = Op("-y,x-y")
    assert (a * a * a).is_identity()
    b = Op("-x+1/2,y+1/2")
    assert (b * b).wrap().is_identity()
    for op in [a, b, Op("y+1/2,x+1/2"), Op("x-y,x")]:
        assert (op * op.inverse()).is_identity()
        assert (op.inverse() * op).is_identity()


def test_combine_order_matches_function_composition():
    a, b = Op("-y,x"), Op("x+1/2,-y")
    xy = np.array([0.1, 0.27])
    assert np.allclose((a * b).apply_to_xy(xy), a.apply_to_xy(b.apply_to_xy(xy)))


def test_rot_type():
    assert Op("x,y").rot_type() == 1
    assert Op("-x,-y").rot_type() == 2
    assert Op("-y,x-y").rot_type() == 3
    assert Op("-y,x").rot_type() == 4
    assert Op("x-y,x").rot_type() == 6
    assert Op("-x,y").rot_type() == -1
    assert Op("y,x").det_rot() == -1


def test_phase_shift_convention():
    """F(hR) = F(h) exp(-2 pi i h.t) for a random structure in p2gg."""
    rng = np.random.default_rng(0)
    xy = rng.random((5, 2))
    op = Op("-x+1/2,y+1/2")
    allxy = np.concatenate((xy, op.apply_to_xy(xy)))

    def F(h):
        return np.exp(2j * np.pi * allxy @ h).sum()

    for h in [np.array([1, 2]), np.array([3, -1]), np.array([2, 5])]:
        lhs = F(op.apply_to_hk(h))
        rhs = F(h) * np.exp(1j * op.phase_shift(h))
        assert np.isclose(lhs, rhs)
