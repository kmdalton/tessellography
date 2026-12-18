# tessellography

**Crystallography in two dimensions, for teaching.**

A real crystal is hard to draw: its atoms, its diffraction pattern and its
electron density are all three-dimensional. In a flat crystal every one of
them fits on a page. tessellography builds 2D crystals in any of the 17
plane groups, computes their structure factors, and turns them into maps and
diffraction patterns you can draw and animate.

Its classes follow [gemmi](https://gemmi.readthedocs.io), so what students
learn here carries over to real crystallographic software.

```{image} _static/build_map.png
:alt: A diffraction pattern next to the electron density it builds
```

## Installation

```bash
pip install git+https://github.com/kmdalton/tessellography
```

## A first crystal

```python
import matplotlib.pyplot as plt
import tessellography as tg

# Three atoms in plane group p4gm
st = tg.Structure((10, 10, 90), "p4gm")
st.add_site([0.12, 0.31], "C", b_iso=4)
st.add_site([0.27, 0.18], "N", b_iso=4)
st.add_site([0.33, 0.40], "O", b_iso=4)

# Structure factors to 1.5 Å, then a map by Fourier synthesis
hk = st.cell.generate_hk(1.5)
hk = hk[st.planegroup.reciprocal_asu().is_in(hk)]
F = tg.StructureFactorCalculator(st.cell).calculate_sf_from_small_structure(st, hk)
data = tg.ComplexAsuData(st.cell, st.planegroup, hk, F)
rho = data.transform_f_phi_to_map(sample_rate=3)

fig, (ax1, ax2) = plt.subplots(1, 2)
tg.plot.plot_symmetry_elements(st.planegroup, st.cell, ax1)
tg.plot.plot_structure(st, ax1)
tg.plot.plot_map(rho, ax2, nx=(0, 2), ny=(0, 2))
```

```{toctree}
:maxdepth: 2
:caption: Contents

tutorials/2d_fft
planegroups
api
```
