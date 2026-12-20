"""
Matplotlib drawings for teaching: cells, structures, plane group diagrams,
maps, single Fourier waves and diffraction patterns.

Every function draws in Cartesian coordinates (Angstrom in real space,
1/Angstrom in reciprocal space) on ``ax``, or on the current axes if none is
given, and sets an equal aspect ratio. Functions that draw data return the
artist, so it can be passed to ``plt.colorbar``; diagram functions return
the axes.

Ranges of cells are given as ``nx=(start, stop)`` like Python's ``range``:
``(0, 1)`` is one cell and ``(-1, 2)`` a 3x3 block centred on it.
"""
import numpy as np
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path

from .unitcell import UnitCell
from .symmetry import PlaneGroup

#: CPK-like colours; elements missing here are drawn in :data:`DEFAULT_COLOR`.
ELEMENT_COLORS = {
    "H": "white", "C": "0.45", "N": "tab:blue", "O": "tab:red", "F": "limegreen",
    "Cl": "limegreen", "Br": "darkred", "I": "darkviolet", "S": "gold",
    "P": "darkorange", "Fe": "darkorange", "Na": "blueviolet", "K": "blueviolet",
    "Ca": "darkgreen", "Mg": "forestgreen", "Zn": "slategray", "Cu": "peru",
}
DEFAULT_COLOR = "hotpink"


def _get_ax(ax):
    if ax is None:
        import matplotlib.pyplot as plt
        ax = plt.gca()
    ax.set_aspect("equal")
    return ax


def _as_cell(cell):
    return cell if isinstance(cell, UnitCell) else UnitCell(*cell)


def _default_cell(planegroup):
    """A cell with unit edges that satisfies the plane group's lattice constraints."""
    return {
        "oblique": UnitCell(1.0, 1.2, 105.0),
        "rectangular": UnitCell(1.0, 1.3, 90.0),
        "square": UnitCell(1.0, 1.0, 90.0),
        "hexagonal": UnitCell(1.0, 1.0, 120.0),
    }[planegroup.lattice]


def _fractional_block(nx, ny, nu, nv):
    """
    Fractional coordinates of a grid covering cells ``nx`` by ``ny``, both
    edges included, and the grid indices they wrap onto.
    """
    iu = np.arange(nx[0] * nu, nx[1] * nu + 1)
    iv = np.arange(ny[0] * nv, ny[1] * nv + 1)
    U, V = np.meshgrid(iu, iv, indexing="ij")
    return np.stack((U / nu, V / nv), axis=-1), (U % nu, V % nv)


def _arrow(ax, start, end, color):
    """An arrow patch; unlike ``ax.annotate`` it is clipped, not dropped, at the axes edge."""
    # add_artist, unlike add_patch, leaves the data limits alone
    return ax.add_artist(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15,
                                         color=color, linewidth=1.5, zorder=5))


def _contourf(ax, cell, fract, z, levels, cmap, **kwargs):
    xy = cell.orthogonalize(fract)
    return ax.contourf(xy[..., 0], xy[..., 1], z, levels=levels, cmap=cmap, **kwargs)


def _tile_points(fract, nx, ny, tol=1e-9):
    """Lattice repeats of fractional points ``(n, 2)`` that fall inside the box, edges included."""
    fract = np.asarray(fract, dtype=float).reshape(-1, 2)
    shifts = np.array([(i, j) for i in range(nx[0] - 1, nx[1] + 1) for j in range(ny[0] - 1, ny[1] + 1)])
    out = (fract[None] + shifts[:, None]).reshape(-1, 2)
    keep = ((out[:, 0] > nx[0] - tol) & (out[:, 0] < nx[1] + tol)
            & (out[:, 1] > ny[0] - tol) & (out[:, 1] < ny[1] + tol))
    return out[keep], np.tile(np.arange(len(fract)), len(shifts))[keep]


# --- real-space diagrams ---------------------------------------------------

def plot_cell(cell, ax=None, nx=(0, 1), ny=(0, 1), color="k", linestyle="--",
              linewidth=1.0, axes=True, labels=True):
    """
    Outline cells ``nx`` by ``ny``, with arrows for the ``a`` and ``b``
    axes of the cell at the origin.
    """
    cell, ax = _as_cell(cell), _get_ax(ax)
    for i in range(nx[0], nx[1] + 1):
        ax.plot(*cell.orthogonalize([[i, ny[0]], [i, ny[1]]]).T, color=color,
                linestyle=linestyle, linewidth=linewidth)
    for j in range(ny[0], ny[1] + 1):
        ax.plot(*cell.orthogonalize([[nx[0], j], [nx[1], j]]).T, color=color,
                linestyle=linestyle, linewidth=linewidth)
    if axes:
        for name, tip in zip("ab", cell.orth.T):
            _arrow(ax, (0, 0), tip, color)
            if labels:
                ax.annotate(name, xy=tip, xytext=(4, 4), textcoords="offset points",
                            color=color, fontstyle="italic", fontsize="large")
    ax.autoscale_view()
    return ax


def plot_structure(structure, ax=None, nx=(0, 1), ny=(0, 1), unit_cell=True, colors=None,
                   size=60, edgecolor="k", **kwargs):
    """
    Draw atoms as discs coloured by element.

    Parameters
    ----------
    unit_cell : bool
        Draw every symmetry copy in the cell (the default) or only the
        asymmetric unit as listed in ``structure.sites``.
    colors : dict, optional
        Element symbol -> colour, overriding :data:`ELEMENT_COLORS`.
    Remaining keyword arguments go to ``ax.scatter``.
    """
    ax = _get_ax(ax)
    colors = {**ELEMENT_COLORS, **(colors or {})}
    sites = structure.get_all_unit_cell_sites() if unit_cell else structure.sites
    fract = np.array([s.fract for s in sites]).reshape(-1, 2)
    shifts = [(i, j) for i in range(*nx) for j in range(*ny)]
    fract = np.concatenate([fract + s for s in shifts])
    c = [colors.get(s.element.name, DEFAULT_COLOR) for s in sites] * len(shifts)
    xy = structure.cell.orthogonalize(fract)
    return ax.scatter(xy[:, 0], xy[:, 1], c=c, s=size, edgecolors=edgecolor, zorder=3, **kwargs)


def _lens():
    """The ITA symbol for a 2-fold rotation point: two circular arcs."""
    t = np.linspace(-np.pi / 3, np.pi / 3, 16)
    right = np.column_stack((np.cos(t) - 0.5, np.sin(t)))
    left = -right
    verts = np.concatenate((right, left, right[:1]))
    return Path(verts, closed=True)


#: Marker for each rotation order, following the ITA symbols.
ROTATION_MARKERS = {2: _lens(), 3: (3, 0, 0), 4: (4, 0, 45), 6: (6, 0, 0)}


def plot_symmetry_elements(planegroup, cell=None, ax=None, nx=(0, 1), ny=(0, 1),
                           color="k", markersize=10, linewidth=1.5, outline=True):
    """
    The plane group diagram of the International Tables: rotation points as
    lenses, triangles, squares and hexagons, mirrors as solid lines and glide
    lines as dashed ones.

    ``cell`` defaults to a unit-edged cell of the right shape.
    """
    pg = PlaneGroup(planegroup)
    cell = _default_cell(pg) if cell is None else _as_cell(cell)
    ax = _get_ax(ax)
    if outline:
        plot_cell(cell, ax, nx, ny, color="0.6", linestyle="-", linewidth=0.8, axes=False)
    for line in pg.reflection_lines():
        style = "-" if line.is_mirror else (0, (4, 3))
        for seg in line.segments(xlim=nx, ylim=ny):
            ax.plot(*cell.orthogonalize(seg).T, color=color, linestyle=style,
                    linewidth=linewidth, solid_capstyle="butt")
    points = pg.rotation_points()
    for order in sorted({p.order for p in points}):
        fract = [np.array(p.fract, dtype=float) for p in points if p.order == order]
        xy = cell.orthogonalize(_tile_points(fract, nx, ny)[0])
        ax.plot(xy[:, 0], xy[:, 1], linestyle="none", marker=ROTATION_MARKERS[order],
                markersize=markersize, color=color, zorder=4)
    ax.autoscale_view()
    return ax


def plot_wyckoff_position(wyckoff, cell=None, ax=None, xy=(0.137, 0.291), nx=(0, 1), ny=(0, 1),
                          color="tab:red", size=40, label=True, **kwargs):
    """
    Mark the equivalent positions of a :class:`WyckoffPosition`, with free
    coordinates taken from ``xy``.
    """
    cell = _default_cell(wyckoff.planegroup) if cell is None else _as_cell(cell)
    ax = _get_ax(ax)
    fract = _tile_points(wyckoff.positions(xy), nx, ny)[0]
    pts = cell.orthogonalize(fract)
    kwargs.setdefault("label", wyckoff.label if label else None)
    return ax.scatter(pts[:, 0], pts[:, 1], color=color, s=size, zorder=5, **kwargs)


# --- maps -----------------------------------------------------------------

def plot_map(grid, ax=None, nx=(0, 1), ny=(0, 1), levels=50, cmap="cividis",
             normalize=True, **kwargs):
    """
    Filled contours of a :class:`FloatGrid` over cells ``nx`` by ``ny``.

    With ``normalize`` the map is shown in units of its standard deviation
    about the mean, as is usual for electron density. Remaining keyword
    arguments go to ``ax.contourf``.
    """
    ax = _get_ax(ax)
    z = np.asarray(grid.array, dtype=float)
    if normalize:
        z = (z - z.mean()) / z.std()
    fract, (iu, iv) = _fractional_block(nx, ny, grid.nu, grid.nv)
    return _contourf(ax, grid.unit_cell, fract, z[iu, iv], levels, cmap, **kwargs)


def wave(cell, hk, F=1.0, fract=None):
    """
    The density contributed by one reflection and its Friedel mate:
    ``(2 / A) Re[F exp(-2 pi i h.x)]``, so that summing waves over unique
    reflections (plus ``F(0,0) / A``) gives the map, as in :mod:`fourier`.
    """
    cell = _as_cell(cell)
    phase = 2 * np.pi * np.asarray(fract, dtype=float) @ np.asarray(hk, dtype=float)
    return 2.0 / cell.area * np.real(F * np.exp(-1j * phase))


def _place_arrow(dvec, phase, lo, hi):
    """
    Start of a crest-to-crest arrow ``dvec`` that lies inside the box
    ``lo``-``hi``, as near the middle as possible; None if none fits.
    Crests are the lines ``x . s = phase + n`` with ``s = dvec / |dvec|^2``.
    """
    s = dvec / (dvec @ dvec)
    inset = 0.03 * (hi - lo).min()
    a, b = lo + inset, hi - inset
    g = np.stack(np.meshgrid(np.linspace(a[0], b[0], 31), np.linspace(a[1], b[1], 31)), -1).reshape(-1, 2)
    offset = g @ s - phase
    on_crest = g - np.outer(offset - np.round(offset), dvec)
    starts = np.concatenate((on_crest, on_crest - dvec))
    inside = np.all((starts >= a) & (starts <= b) & (starts + dvec >= a) & (starts + dvec <= b), axis=1)
    if not inside.any():
        return None
    starts = starts[inside]
    return starts[np.argmin(np.linalg.norm(starts + dvec / 2 - (lo + hi) / 2, axis=1))]


def plot_wave(cell, hk, F=1.0, ax=None, nx=(0, 1), ny=(0, 1), npoints=60, levels=50,
              cmap="cividis", arrow=True, color="w", unit_cell=True, **kwargs):
    """
    Filled contours of a single Fourier component (see :func:`wave`).

    A plane wave has no edges, so it fills a rectangle around cells ``nx``
    by ``ny``, which are outlined when ``unit_cell`` is set. The colour scale
    is symmetric about zero and fixed by ``|F|``, so waves of different
    strength can be compared. With ``arrow``, an arrow one period ``d`` long
    is drawn along the scattering vector from one crest to the next; the view
    is widened if needed so that the whole arrow fits.
    """
    cell, ax = _as_cell(cell), _get_ax(ax)
    corners = cell.orthogonalize([[nx[0], ny[0]], [nx[1], ny[0]], [nx[0], ny[1]], [nx[1], ny[1]]])
    lo, hi = corners.min(0), corners.max(0)
    pad = 0.05 * (hi - lo).max()
    lo, hi = lo - pad, hi + pad
    start = None
    if arrow and np.any(hk):
        s = cell.calculate_s(hk)
        dvec = s / (s @ s)
        phase = np.angle(F) / (2 * np.pi)
        while (start := _place_arrow(dvec, phase, lo, hi)) is None:
            step = 0.1 * np.linalg.norm(dvec)
            lo, hi = lo - step, hi + step
    # npoints per cell edge, at the same spacing over the whole rectangle
    n = np.ceil(npoints * (hi - lo) / min(cell.a, cell.b)).astype(int) + 1
    X, Y = np.meshgrid(np.linspace(lo[0], hi[0], n[0]), np.linspace(lo[1], hi[1], n[1]), indexing="ij")
    z = wave(cell, hk, F, cell.fractionalize(np.stack((X, Y), -1)))
    vmax = 2.0 * max(abs(F), 1e-12) / cell.area
    out = ax.contourf(X, Y, z, levels=np.linspace(-vmax, vmax, levels), cmap=cmap, **kwargs)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    if unit_cell:
        plot_cell(cell, ax, nx=nx, ny=ny, color=color, axes=False)
    if start is not None:
        _arrow(ax, start, start + dvec, color)
    return out


# --- reciprocal space -----------------------------------------------------

def plot_diffraction(data, ax=None, color="phase", anomalous=False, size=(1.0, 60.0),
                     cmap=None, **kwargs):
    """
    The diffraction pattern of a :class:`ComplexAsuData` as spots at the
    scattering vectors, with area proportional to intensity.

    Parameters
    ----------
    color : {"phase", "intensity"} or a colour
        ``"phase"`` colours spots by phase in degrees on a cyclic map
        (what an experiment cannot measure); ``"intensity"`` by ``|F|^2``.
    anomalous : bool
        Keep Friedel mates as given instead of generating them.
    size : (float, float)
        Smallest and largest spot area in points squared.
    Remaining keyword arguments go to ``ax.scatter``.
    """
    ax = _get_ax(ax)
    p1 = data.expand_to_p1(friedel=not anomalous)
    s = p1.unit_cell.calculate_s(p1.miller_array)
    intensity = np.abs(p1.value_array) ** 2
    scaled = intensity / intensity.max() if len(p1) and intensity.max() > 0 else intensity
    area = size[0] + (size[1] - size[0]) * scaled
    if color == "phase":
        kwargs.update(c=np.rad2deg(np.angle(p1.value_array)), cmap=cmap or "twilight",
                      vmin=-180.0, vmax=180.0)
    elif color == "intensity":
        kwargs.update(c=intensity, cmap=cmap or "gray")
    else:
        kwargs.update(color=color)
    return ax.scatter(s[:, 0], s[:, 1], s=area, **kwargs)
