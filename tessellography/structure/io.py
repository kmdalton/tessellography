"""
Reading, writing and flattening structures.
"""
import numpy as np


def read_pdb_xyz(pdb_file, heavy=True):
    """Cartesian coordinates ``(n, 3)`` and element symbols from ATOM/HETATM records."""
    xyz, elements = [], []
    with open(pdb_file) as f:
        for line in f:
            if line[:6] not in ("ATOM  ", "HETATM"):
                continue
            element = line[76:78].strip() or line[12:14].strip().lstrip("0123456789")
            element = element.capitalize()
            if heavy and element in ("H", "D"):
                continue
            xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            elements.append(element)
    return np.array(xyz), elements


def flatten(xyz, method="pca", random_state=1234):
    """
    Project 3D coordinates into the plane.

    ``"pca"`` projects onto the two principal axes (orthogonal projection,
    so it shortens bonds tilted out of the plane). ``"mds"`` finds the 2D
    configuration whose interatomic distances best match the 3D ones and
    requires scikit-learn.
    """
    xyz = np.asarray(xyz, dtype=float)
    centered = xyz - xyz.mean(0)
    if method == "pca":
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        return centered @ vt[:2].T
    if method == "mds":
        try:
            from sklearn.manifold import MDS
        except ImportError as e:
            raise ImportError("method='mds' requires scikit-learn: pip install tessellography[pdb]") from e
        return MDS(2, metric=True, random_state=random_state).fit_transform(centered)
    raise ValueError(f"Unknown flattening method {method!r}")


_HEADER = "# tessellography structure"


def write_structure(structure, path):
    """Write a structure to a small, human-editable text format."""
    lines = [
        _HEADER,
        f"name {structure.name}",
        "cell {:.6f} {:.6f} {:.6f}".format(*structure.cell.parameters),
        f"planegroup {structure.planegroup.hm}",
        "label element x y occ B",
    ]
    for s in structure.sites:
        lines.append(f"{s.label} {s.element.name} {s.fract[0]:.6f} {s.fract[1]:.6f} {s.occ:.4f} {s.b_iso:.4f}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def read_structure(path):
    """Read a structure written by :func:`write_structure`."""
    from .structure import Structure, Site
    name, cell, pg, sites = "", None, "p1", []
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip()]
    if not lines or lines[0] != _HEADER:
        raise ValueError(f"{path} is not a tessellography structure file")
    body = False
    for line in lines[1:]:
        key, _, rest = line.partition(" ")
        if body:
            label, el, x, y, occ, b = line.split()
            sites.append(Site([float(x), float(y)], el, label=label, occ=float(occ), b_iso=float(b)))
        elif key == "name":
            name = rest
        elif key == "cell":
            cell = tuple(float(v) for v in rest.split())
        elif key == "planegroup":
            pg = rest
        elif key == "label":
            body = True
    return Structure(cell, pg, sites, name)
