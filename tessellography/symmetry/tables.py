"""
Tabulated data for the 17 plane groups.

General positions follow the numbering of the International Tables for
Crystallography, Vol. A, so that ``operations()[i]`` is coordinate ``(i+1)``
of the ITA general-position list. Centring vectors are listed separately.

Alternative settings (e.g. ``p11m``) share the ITA number of their standard
setting, like the alternative settings of space groups in gemmi.
"""
from collections import namedtuple

PlaneGroupEntry = namedtuple(
    "PlaneGroupEntry",
    [
        "number",       # ITA number, 1-17
        "hm",           # short Hermann-Mauguin symbol
        "full_hm",      # full symbol
        "lattice",      # crystal system: oblique, rectangular, square, hexagonal
        "bravais",      # 2D Bravais lattice symbol: mp, op, oc, tp, hp
        "point_group",  # point group symbol
        "laue",         # Laue class (point group + 2-fold)
        "ops",          # general positions as pairs (ITA order)
        "centring",     # extra centring vectors
        "standard",     # True for the ITA standard setting
    ],
)

_C = ["1/2,1/2"]

PLANE_GROUPS = [
    PlaneGroupEntry(1, "p1", "p1", "oblique", "mp", "1", "2",
                    ["x,y"], [], True),
    PlaneGroupEntry(2, "p2", "p2", "oblique", "mp", "2", "2",
                    ["x,y", "-x,-y"], [], True),
    PlaneGroupEntry(3, "pm", "p1m1", "rectangular", "op", "m", "2mm",
                    ["x,y", "-x,y"], [], True),
    PlaneGroupEntry(3, "p11m", "p11m", "rectangular", "op", "m", "2mm",
                    ["x,y", "x,-y"], [], False),
    PlaneGroupEntry(4, "pg", "p1g1", "rectangular", "op", "m", "2mm",
                    ["x,y", "-x,y+1/2"], [], True),
    PlaneGroupEntry(4, "p11g", "p11g", "rectangular", "op", "m", "2mm",
                    ["x,y", "x+1/2,-y"], [], False),
    PlaneGroupEntry(5, "cm", "c1m1", "rectangular", "oc", "m", "2mm",
                    ["x,y", "-x,y"], _C, True),
    PlaneGroupEntry(5, "c11m", "c11m", "rectangular", "oc", "m", "2mm",
                    ["x,y", "x,-y"], _C, False),
    PlaneGroupEntry(6, "p2mm", "p2mm", "rectangular", "op", "2mm", "2mm",
                    ["x,y", "-x,-y", "-x,y", "x,-y"], [], True),
    PlaneGroupEntry(7, "p2mg", "p2mg", "rectangular", "op", "2mm", "2mm",
                    ["x,y", "-x,-y", "-x+1/2,y", "x+1/2,-y"], [], True),
    PlaneGroupEntry(7, "p2gm", "p2gm", "rectangular", "op", "2mm", "2mm",
                    ["x,y", "-x,-y", "-x,y+1/2", "x,-y+1/2"], [], False),
    PlaneGroupEntry(8, "p2gg", "p2gg", "rectangular", "op", "2mm", "2mm",
                    ["x,y", "-x,-y", "-x+1/2,y+1/2", "x+1/2,-y+1/2"], [], True),
    PlaneGroupEntry(9, "c2mm", "c2mm", "rectangular", "oc", "2mm", "2mm",
                    ["x,y", "-x,-y", "-x,y", "x,-y"], _C, True),
    PlaneGroupEntry(10, "p4", "p4", "square", "tp", "4", "4",
                    ["x,y", "-x,-y", "-y,x", "y,-x"], [], True),
    PlaneGroupEntry(11, "p4mm", "p4mm", "square", "tp", "4mm", "4mm",
                    ["x,y", "-x,-y", "-y,x", "y,-x", "-x,y", "x,-y", "y,x", "-y,-x"], [], True),
    PlaneGroupEntry(12, "p4gm", "p4gm", "square", "tp", "4mm", "4mm",
                    ["x,y", "-x,-y", "-y,x", "y,-x",
                     "-x+1/2,y+1/2", "x+1/2,-y+1/2", "y+1/2,x+1/2", "-y+1/2,-x+1/2"], [], True),
    PlaneGroupEntry(13, "p3", "p3", "hexagonal", "hp", "3", "6",
                    ["x,y", "-y,x-y", "-x+y,-x"], [], True),
    PlaneGroupEntry(14, "p3m1", "p3m1", "hexagonal", "hp", "3m", "6mm",
                    ["x,y", "-y,x-y", "-x+y,-x", "-y,-x", "-x+y,y", "x,x-y"], [], True),
    PlaneGroupEntry(15, "p31m", "p31m", "hexagonal", "hp", "3m", "6mm",
                    ["x,y", "-y,x-y", "-x+y,-x", "y,x", "x-y,-y", "-x,-x+y"], [], True),
    PlaneGroupEntry(16, "p6", "p6", "hexagonal", "hp", "6", "6",
                    ["x,y", "-y,x-y", "-x+y,-x", "-x,-y", "y,-x+y", "x-y,x"], [], True),
    PlaneGroupEntry(17, "p6mm", "p6mm", "hexagonal", "hp", "6mm", "6mm",
                    ["x,y", "-y,x-y", "-x+y,-x", "-x,-y", "y,-x+y", "x-y,x",
                     "-y,-x", "-x+y,y", "x,x-y", "y,x", "x-y,-y", "-x,-x+y"], [], True),
]

#: Extra names that resolve to a table entry (normalised: lowercase, no spaces).
ALIASES = {
    "p2mm": "p2mm", "pmm": "p2mm", "pmm2": "p2mm",
    "pmg": "p2mg", "pmg2": "p2mg",
    "pgg": "p2gg", "pgg2": "p2gg",
    "cmm": "c2mm", "cmm2": "c2mm",
    "p4m": "p4mm", "p4g": "p4gm",
    "p6m": "p6mm",
    "p1m1": "pm", "p1g1": "pg", "c1m1": "cm",
}

#: The 10 crystallographic plane point groups with their Laue classes.
POINT_GROUPS = {
    "1": "2", "2": "2", "m": "2mm", "2mm": "2mm",
    "4": "4", "4mm": "4mm", "3": "6", "3m": "6mm", "6": "6", "6mm": "6mm",
}

#: Cell constraints by crystal system.
LATTICE_CONSTRAINTS = {
    "oblique": dict(),
    "rectangular": dict(gamma=90.0),
    "square": dict(a_eq_b=True, gamma=90.0),
    "hexagonal": dict(a_eq_b=True, gamma=120.0),
}
