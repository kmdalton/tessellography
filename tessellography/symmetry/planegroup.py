"""
Plane groups and lookup functions, modelled on ``gemmi.SpaceGroup``.
"""
import numpy as np
from .op import Op
from .groupops import GroupOps
from .elements import rotation_points, reflection_lines
from .tables import PLANE_GROUPS, ALIASES, LATTICE_CONSTRAINTS


def _normalise(name):
    return name.replace(" ", "").replace("_", "").lower()


class PlaneGroup:
    """
    One of the 17 plane groups (in a particular setting).

    Usually obtained with :func:`find_planegroup_by_name` or
    :func:`find_planegroup_by_number`, or directly as ``PlaneGroup("p2gg")``.
    """

    def __init__(self, name_or_number):
        if isinstance(name_or_number, PlaneGroup):
            entry = name_or_number._entry
        elif isinstance(name_or_number, (int, np.integer)):
            entry = _find_entry_by_number(int(name_or_number))
        else:
            entry = _find_entry_by_name(name_or_number)
        if entry is None:
            raise ValueError(f"Unknown plane group {name_or_number!r}")
        self._entry = entry
        self._ops = None

    # --- identity --------------------------------------------------------
    @property
    def number(self):
        """ITA number (1-17)."""
        return self._entry.number

    @property
    def hm(self):
        """Short Hermann-Mauguin symbol, e.g. ``"p2gg"``."""
        return self._entry.hm

    @property
    def full_hm(self):
        return self._entry.full_hm

    def xhm(self):
        return self.hm

    @property
    def lattice(self):
        """Crystal system: ``oblique``, ``rectangular``, ``square`` or ``hexagonal``."""
        return self._entry.lattice

    def crystal_system_str(self):
        return self.lattice

    @property
    def bravais(self):
        """2D Bravais lattice symbol (``mp``, ``op``, ``oc``, ``tp``, ``hp``)."""
        return self._entry.bravais

    @property
    def centring_type(self):
        """``"p"`` (primitive) or ``"c"`` (centred)."""
        return self.hm[0]

    @property
    def is_standard_setting(self):
        return self._entry.standard

    def point_group_hm(self):
        return self._entry.point_group

    def laue_str(self):
        return self._entry.laue

    def __repr__(self):
        return f"<tessellography.PlaneGroup(\"{self.hm}\")>"

    def __str__(self):
        return self.hm

    def __eq__(self, other):
        if isinstance(other, str):
            try:
                other = PlaneGroup(other)
            except ValueError:
                return False
        if not isinstance(other, PlaneGroup):
            return NotImplemented
        return self._entry == other._entry

    def __hash__(self):
        return hash(self.hm)

    # --- operations ------------------------------------------------------
    def operations(self):
        """The group's operators as a :class:`GroupOps`."""
        if self._ops is None:
            sym = [Op(t) for t in self._entry.ops]
            cens = [np.zeros(2, dtype=int)] + [Op(f"x+{c.split(',')[0]},y+{c.split(',')[1]}").tran
                                              for c in self._entry.centring]
            self._ops = GroupOps(sym, cens)
        return self._ops

    def order(self):
        """Number of general positions in the conventional cell."""
        return self.operations().order()

    def is_centrosymmetric(self):
        return self.operations().is_centrosymmetric()

    def is_symmorphic(self):
        return self.operations().is_symmorphic()

    def is_enantiomorphic(self):
        """Plane groups never have enantiomorphic partners."""
        return False

    def is_sohncke(self):
        """True if the group contains no reflections (chiral motifs allowed)."""
        return all(op.det_rot() > 0 for op in self.operations().sym_ops)

    def reciprocal_asu(self):
        from .asu import ReciprocalAsu
        return ReciprocalAsu(self)

    def laue_group(self):
        """The symmorphic plane group of the Laue class (point group + 2-fold)."""
        return find_planegroup_by_ops(self.operations().patterson_group())

    def patterson_group(self):
        """Plane group of the Patterson function (centring kept, translations dropped)."""
        return self.laue_group()

    # --- cells -----------------------------------------------------------
    def cell_constraints(self):
        return dict(LATTICE_CONSTRAINTS[self.lattice])

    def is_compatible_cell(self, cell, tol=1e-3):
        """True if ``cell`` (a :class:`UnitCell`) satisfies this lattice's metric constraints."""
        cons = LATTICE_CONSTRAINTS[self.lattice]
        if "gamma" in cons and abs(cell.gamma - cons["gamma"]) > tol:
            return False
        if cons.get("a_eq_b") and abs(cell.a - cell.b) > tol * max(cell.a, cell.b):
            return False
        return True

    # --- geometry --------------------------------------------------------
    def rotation_points(self):
        """All rotation points in one unit cell as :class:`RotationPoint` objects."""
        return rotation_points(self.operations())

    def reflection_lines(self):
        """The distinct mirror and glide lines as :class:`ReflectionLine` objects."""
        return reflection_lines(self.operations())

    def wyckoff_positions(self):
        """The :class:`WyckoffPosition` list in ITA order, general position first."""
        from .wyckoff import wyckoff_positions
        return wyckoff_positions(self)


def _find_entry_by_number(number):
    for e in PLANE_GROUPS:
        if e.number == number and e.standard:
            return e
    return None


def _find_entry_by_name(name):
    key = _normalise(name)
    key = ALIASES.get(key, key)
    for e in PLANE_GROUPS:
        if _normalise(e.hm) == key or _normalise(e.full_hm) == key:
            return e
    return None


def find_planegroup_by_name(name):
    """Look up a plane group by Hermann-Mauguin symbol; returns ``None`` if unknown."""
    e = _find_entry_by_name(name)
    return None if e is None else PlaneGroup(e.hm)


def find_planegroup_by_number(number):
    """Look up the standard setting of plane group ``number`` (1-17)."""
    e = _find_entry_by_number(number)
    return None if e is None else PlaneGroup(e.hm)


def find_planegroup_by_ops(groupops):
    """Identify the plane group (any tabulated setting) that has exactly these operators."""
    target = {op for op in groupops}
    for e in PLANE_GROUPS:
        pg = PlaneGroup(e.hm)
        if {op for op in pg.operations()} == target:
            return pg
    return None


def planegroup_table(standard_only=False):
    """All tabulated plane groups, standard settings first by number."""
    entries = [e for e in PLANE_GROUPS if e.standard or not standard_only]
    return [PlaneGroup(e.hm) for e in entries]
