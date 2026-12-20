---
file_format: mystnb
kernelspec:
  name: python3
---

# The 17 plane groups

Every repeating pattern in the plane has the symmetry of one of 17 plane
groups. The diagrams below follow the International Tables for
Crystallography: rotation points are drawn as lenses (2-fold), triangles
(3-fold), squares (4-fold) and hexagons (6-fold), mirror lines as solid lines
and glide lines as dashed ones. Each is computed from the group's symmetry
operators by {meth}`~tessellography.PlaneGroup.rotation_points` and
{meth}`~tessellography.PlaneGroup.reflection_lines`.

```{code-cell} ipython3
:tags: [hide-input]
import matplotlib.pyplot as plt
import tessellography as tg

groups = tg.planegroup_table(standard_only=True)
fig, axs = plt.subplots(3, 6, figsize=(15, 8.5))
for ax, pg in zip(axs.flat, groups):
    tg.plot.plot_symmetry_elements(pg, ax=ax, markersize=8)
    ax.set_title(f"{pg.number}. {pg.hm}")
for ax in axs.flat:
    ax.set_axis_off()
fig.tight_layout()
```

## Wyckoff positions

An atom on a symmetry element has fewer copies in the cell than one in a
general position. The sets of equivalent positions are the Wyckoff
positions, labelled by multiplicity and a letter. Here are those of *p4gm*,
with the copies of each position marked in red:

```{code-cell} ipython3
:tags: [hide-input]
pg = tg.PlaneGroup("p4gm")
positions = pg.wyckoff_positions()
fig, axs = plt.subplots(1, len(positions), figsize=(13, 3.6))
for ax, w in zip(axs, positions):
    tg.plot.plot_symmetry_elements(pg, ax=ax, markersize=8)
    tg.plot.plot_wyckoff_position(w, ax=ax, xy=(0.12, 0.3), size=50)
    ax.set_title(f"{w.label}   site symmetry {w.site_symmetry}")
    ax.set_axis_off()
fig.tight_layout()
```

The table lists every group's positions with one representative
coordinate each. The site-symmetry symbols are oriented: each place in
the symbol is a lattice direction, and a dot means no symmetry along it.

```{code-cell} ipython3
:tags: [hide-input]
import pandas as pd

rows = [(f"{pg.number}. {pg.hm}", w.label, w.site_symmetry, str(w.representative))
        for pg in groups for w in pg.wyckoff_positions()]
table = pd.DataFrame(rows, columns=["plane group", "position", "site symmetry", "coordinates"])
table.style.hide(axis="index")
```
