"""
Wyckoff positions of the plane groups.

Only the conventions are tabulated: letters, oriented site-symmetry symbols
and one representative coordinate, following the International Tables for
Crystallography, Vol. A. Multiplicities, full coordinate lists and
site-symmetry operators are derived from the group's operators.
"""
import numpy as np
from .op import Op, DEN

#: ``(letter, site symmetry, representative)`` for each group, in ITA order
#: (general position first).
_TABLE = {
    "p1": [("a", "1", "x,y")],
    "p2": [("e", "1", "x,y"), ("d", "2", "1/2,1/2"), ("c", "2", "1/2,0"),
           ("b", "2", "0,1/2"), ("a", "2", "0,0")],
    "pm": [("c", "1", "x,y"), ("b", ".m.", "1/2,y"), ("a", ".m.", "0,y")],
    "p11m": [("c", "1", "x,y"), ("b", "..m", "x,1/2"), ("a", "..m", "x,0")],
    "pg": [("a", "1", "x,y")],
    "p11g": [("a", "1", "x,y")],
    "cm": [("b", "1", "x,y"), ("a", ".m.", "0,y")],
    "c11m": [("b", "1", "x,y"), ("a", "..m", "x,0")],
    "p2mm": [("i", "1", "x,y"), ("h", ".m.", "1/2,y"), ("g", ".m.", "0,y"),
             ("f", "..m", "x,1/2"), ("e", "..m", "x,0"), ("d", "2mm", "1/2,1/2"),
             ("c", "2mm", "1/2,0"), ("b", "2mm", "0,1/2"), ("a", "2mm", "0,0")],
    "p2mg": [("d", "1", "x,y"), ("c", ".m.", "1/4,y"), ("b", "2..", "0,1/2"), ("a", "2..", "0,0")],
    "p2gm": [("d", "1", "x,y"), ("c", "..m", "x,1/4"), ("b", "2..", "1/2,0"), ("a", "2..", "0,0")],
    "p2gg": [("c", "1", "x,y"), ("b", "2..", "1/2,0"), ("a", "2..", "0,0")],
    "c2mm": [("f", "1", "x,y"), ("e", ".m.", "0,y"), ("d", "..m", "x,0"),
             ("c", "2..", "1/4,1/4"), ("b", "2mm", "0,1/2"), ("a", "2mm", "0,0")],
    "p4": [("d", "1", "x,y"), ("c", "2..", "1/2,0"), ("b", "4..", "1/2,1/2"), ("a", "4..", "0,0")],
    "p4mm": [("g", "1", "x,y"), ("f", "..m", "x,x"), ("e", ".m.", "x,1/2"), ("d", ".m.", "x,0"),
             ("c", "2mm.", "1/2,0"), ("b", "4mm", "1/2,1/2"), ("a", "4mm", "0,0")],
    "p4gm": [("d", "1", "x,y"), ("c", "..m", "x,x+1/2"), ("b", "2.mm", "1/2,0"), ("a", "4..", "0,0")],
    "p3": [("d", "1", "x,y"), ("c", "3..", "2/3,1/3"), ("b", "3..", "1/3,2/3"), ("a", "3..", "0,0")],
    "p3m1": [("e", "1", "x,y"), ("d", ".m.", "x,-x"), ("c", "3m.", "2/3,1/3"),
             ("b", "3m.", "1/3,2/3"), ("a", "3m.", "0,0")],
    "p31m": [("d", "1", "x,y"), ("c", "..m", "x,0"), ("b", "3..", "1/3,2/3"), ("a", "3.m", "0,0")],
    "p6": [("d", "1", "x,y"), ("c", "2..", "1/2,0"), ("b", "3..", "1/3,2/3"), ("a", "6..", "0,0")],
    "p6mm": [("f", "1", "x,y"), ("e", ".m.", "x,-x"), ("d", "..m", "x,0"), ("c", "2mm", "1/2,0"),
             ("b", "3m.", "1/3,2/3"), ("a", "6mm", "0,0")],
}


class WyckoffPosition:
    """
    A set of symmetry-equivalent positions sharing one kind of site symmetry.

    Usually obtained from :meth:`PlaneGroup.wyckoff_positions`.

    Attributes
    ----------
    planegroup : PlaneGroup
    letter : str
    site_symmetry : str
        Oriented symbol, e.g. ``".m."``; dots mark directions without symmetry.
    coordinates : list of Op
        Every equivalent position in the cell (centred copies included), as
        a map from the free parameters ``x, y``. ``str()`` gives e.g. ``"-x,x+1/2"``.
    """

    def __init__(self, planegroup, letter, site_symmetry, representative):
        self.planegroup = planegroup
        self.letter = letter
        self.site_symmetry = site_symmetry
        # dict rather than set: removes duplicates but keeps the ITA order
        rep = Op(representative)
        self.coordinates = list(dict.fromkeys((op * rep).wrap() for op in planegroup.operations()))

    def __repr__(self):
        return (f"<tessellography.WyckoffPosition {self.planegroup.hm} {self.label} "
                f"{self.site_symmetry} ({self.representative})>")

    @property
    def representative(self):
        """The first listed coordinate."""
        return self.coordinates[0]

    @property
    def multiplicity(self):
        """Number of equivalent positions in the unit cell."""
        return len(self.coordinates)

    @property
    def label(self):
        """Multiplicity and letter, e.g. ``"4c"``."""
        return f"{self.multiplicity}{self.letter}"

    @property
    def degrees_of_freedom(self):
        """Free coordinates: 0 for a point, 1 on a mirror line, 2 for the general position."""
        return int(np.linalg.matrix_rank(self.representative.rot))

    @property
    def is_general(self):
        return self.degrees_of_freedom == 2

    def site_symmetry_ops(self):
        """The operators, lattice translations included, that leave the representative in place."""
        rep = self.representative
        out = []
        for op in self.planegroup.operations():
            image = op * rep
            shift = rep.tran - image.tran
            if np.array_equal(image.rot, rep.rot) and not np.any(shift % DEN):
                out.append(op.translated(shift))
        return out

    def positions(self, xy=(0.0, 0.0)):
        """
        Fractional coordinates of all equivalent positions, shape ``(multiplicity, 2)``.

        ``xy`` supplies the free parameters; components that this position
        does not use are ignored.
        """
        return np.array([np.mod(c.apply_to_xy(xy), 1.0) for c in self.coordinates])


def wyckoff_positions(planegroup):
    """The Wyckoff positions of ``planegroup`` in ITA order, general position first."""
    return [WyckoffPosition(planegroup, *row) for row in _TABLE[planegroup.hm]]
