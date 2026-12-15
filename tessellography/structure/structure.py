"""
Flatland crystal structures, modelled on ``gemmi.SmallStructure``.
"""
import copy
import numpy as np
import pandas as pd

from ..unitcell import UnitCell
from ..symmetry import PlaneGroup
from .element import Element


class Site:
    """
    An atom site in the asymmetric unit.

    Parameters
    ----------
    fract : array-like
        Fractional coordinates ``(x, y)``.
    element : str or Element
    label : str, optional
    occ : float
        Occupancy.
    b_iso : float
        Isotropic displacement parameter B (square Angstrom).
    fprime, fdoubleprime : float, optional
        Anomalous corrections overriding the element's tabulated values.
    """

    def __init__(self, fract, element="C", label=None, occ=1.0, b_iso=0.0,
                 fprime=None, fdoubleprime=None):
        self.fract = np.asarray(fract, dtype=float).reshape(2)
        self.element = Element(element)
        self.label = label if label is not None else self.element.name
        self.occ = float(occ)
        self.b_iso = float(b_iso)
        self.fprime = fprime
        self.fdoubleprime = fdoubleprime

    def __repr__(self):
        x, y = self.fract
        return f"<tessellography.Site {self.label} {self.element.name} ({x:.4f}, {y:.4f}) occ={self.occ:g} B={self.b_iso:g}>"

    def clone(self):
        return copy.deepcopy(self)

    def orth(self, cell):
        """Cartesian position in ``cell``."""
        return cell.orthogonalize(self.fract)

    def anomalous(self, use_tabulated=True):
        """``(f', f'')`` for this site."""
        fp = self.fprime if self.fprime is not None else (self.element.fprime if use_tabulated else 0.0)
        fpp = self.fdoubleprime if self.fdoubleprime is not None else (self.element.fdoubleprime if use_tabulated else 0.0)
        return fp, fpp


class Structure:
    """
    A 2D crystal: a unit cell, a plane group, and the sites of its asymmetric unit.

    Parameters
    ----------
    cell : UnitCell or tuple
    planegroup : PlaneGroup or str
    sites : list of Site, optional
    name : str, optional
    """

    def __init__(self, cell, planegroup="p1", sites=None, name=""):
        self.cell = cell if isinstance(cell, UnitCell) else UnitCell(*cell)
        self.planegroup = PlaneGroup(planegroup)
        self.sites = list(sites) if sites is not None else []
        self.name = name

    def __repr__(self):
        return (f"<tessellography.Structure {self.name!r} {self.planegroup.hm} "
                f"{self.cell.parameters} with {len(self.sites)} sites>")

    def __len__(self):
        return len(self.sites)

    def __iter__(self):
        return iter(self.sites)

    def __getitem__(self, i):
        return self.sites[i]

    def clone(self):
        return copy.deepcopy(self)

    # --- construction ----------------------------------------------------
    def add_site(self, fract, element="C", **kwargs):
        site = Site(fract, element, **kwargs)
        self.sites.append(site)
        return site

    @classmethod
    def from_arrays(cls, fract, elements=None, cell=(10.0, 10.0, 90.0), planegroup="p1",
                    occ=1.0, b_iso=0.0, labels=None, name=""):
        """Build a structure from an ``(n, 2)`` array of fractional coordinates."""
        fract = np.atleast_2d(np.asarray(fract, dtype=float))
        n = fract.shape[0]
        elements = ["C"] * n if elements is None else list(elements)
        occ = np.broadcast_to(occ, n)
        b_iso = np.broadcast_to(b_iso, n)
        labels = [None] * n if labels is None else list(labels)
        sites = [Site(f, e, label=l, occ=o, b_iso=b) for f, e, l, o, b in zip(fract, elements, labels, occ, b_iso)]
        return cls(cell, planegroup, sites, name)

    @classmethod
    def from_cartesian(cls, xy, elements=None, gamma=90.0, padding=0.15, planegroup="p1", **kwargs):
        """
        Place a Cartesian motif in the smallest cell with angle ``gamma`` that
        encloses it with fractional ``padding`` on every side.
        """
        xy = np.asarray(xy, dtype=float)
        x, y = xy[:, 0], xy[:, 1]
        y = y - y.min()
        ypad = padding * (y.max() - y.min())
        y = y + ypad
        b = (y.max() + ypad) / np.sin(np.deg2rad(gamma))
        xpad = padding * (x.max() - x.min())
        tg = np.tan(np.deg2rad(gamma))
        rel_x = x - y / tg
        x = x - rel_x.min() + xpad
        rel_x = x - y / tg
        a = rel_x.max() + xpad
        cell = UnitCell(a, b, gamma)
        fract = cell.fractionalize(np.column_stack((x, y)))
        return cls.from_arrays(fract, elements, cell, planegroup, **kwargs)

    @classmethod
    def from_pdb(cls, pdb_file, heavy=True, method="pca", random_state=1234, **kwargs):
        """
        Read a PDB file and flatten it into the plane.

        Parameters
        ----------
        method : {"pca", "mds"}
            ``"pca"`` projects onto the best-fit plane (no extra dependencies).
            ``"mds"`` uses metric multidimensional scaling, which better
            preserves bond lengths; it requires scikit-learn.
        Remaining keyword arguments go to :meth:`from_cartesian`.
        """
        from .io import read_pdb_xyz, flatten
        xyz, elements = read_pdb_xyz(pdb_file, heavy=heavy)
        xy = flatten(xyz, method=method, random_state=random_state)
        return cls.from_cartesian(xy, elements, **kwargs)

    # --- symmetry --------------------------------------------------------
    def get_all_unit_cell_sites(self, tol=0.1):
        """
        Expand the asymmetric unit by the plane group and wrap into ``[0, 1)``.

        Copies closer than ``tol`` Angstrom (atoms on special positions) are
        merged, as in gemmi.
        """
        out = []
        for site in self.sites:
            images = []
            for op in self.planegroup.operations():
                f = np.mod(op.apply_to_xy(site.fract), 1.0)
                if any(self.cell.distance(f, g) < tol for g in images):
                    continue
                images.append(f)
                s = site.clone()
                s.fract = f
                out.append(s)
        return out

    def site_multiplicity(self, site, tol=0.1):
        """Number of copies of ``site`` in the unit cell."""
        images = []
        for op in self.planegroup.operations():
            f = np.mod(op.apply_to_xy(site.fract), 1.0)
            if not any(self.cell.distance(f, g) < tol for g in images):
                images.append(f)
        return len(images)

    def expand_to_p1(self):
        """A new P1 structure containing every site in the unit cell."""
        return Structure(self.cell, "p1", self.get_all_unit_cell_sites(), self.name)

    # --- arrays ----------------------------------------------------------
    @property
    def fract(self):
        return np.array([s.fract for s in self.sites]).reshape(-1, 2)

    @fract.setter
    def fract(self, value):
        value = np.asarray(value, dtype=float).reshape(-1, 2)
        for s, f in zip(self.sites, value):
            s.fract = f

    @property
    def xy(self):
        """Cartesian coordinates of the asymmetric unit, ``(n, 2)``."""
        return self.cell.orthogonalize(self.fract)

    @property
    def elements(self):
        return [s.element.name for s in self.sites]

    def to_dataframe(self, unit_cell=False):
        sites = self.get_all_unit_cell_sites() if unit_cell else self.sites
        xy = self.cell.orthogonalize(np.array([s.fract for s in sites]).reshape(-1, 2))
        return pd.DataFrame({
            "label": [s.label for s in sites],
            "element": [s.element.name for s in sites],
            "x": [s.fract[0] for s in sites],
            "y": [s.fract[1] for s in sites],
            "X": xy[:, 0],
            "Y": xy[:, 1],
            "occ": [s.occ for s in sites],
            "B": [s.b_iso for s in sites],
        })

    def tile(self, nx=(-1, 2), ny=(-1, 2)):
        """
        Fractional coordinates and elements of all atoms in a block of cells,
        for drawing lattices. Returns ``(fract, elements)``.
        """
        sites = self.get_all_unit_cell_sites()
        f = np.array([s.fract for s in sites])
        el = [s.element.name for s in sites]
        out_f, out_e = [], []
        for i in range(*nx):
            for j in range(*ny):
                out_f.append(f + [i, j])
                out_e.extend(el)
        return np.concatenate(out_f), out_e
