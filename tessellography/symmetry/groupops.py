"""
Groups of plane symmetry operators, modelled on ``gemmi.GroupOps``.

All reflection-level properties (systematic absences, centricity, epsilon
factors) are derived from the operators themselves rather than from tables.
Every method that takes Miller indices accepts a single ``(2,)`` index or an
``(n, 2)`` array and is vectorised over the latter.
"""
from math import gcd
import numpy as np
from .op import Op, DEN


def _as_hk(hk):
    hk = np.asarray(hk, dtype=int)
    single = hk.ndim == 1
    return np.atleast_2d(hk), single


def _maybe_scalar(x, single):
    return x[0] if single else x


class GroupOps:
    """
    A plane group as a list of symmetry operators and centring vectors.

    Parameters
    ----------
    sym_ops : list of Op
        Coset representatives with respect to the lattice translations
        (one per element of the point group), first being the identity.
    cen_ops : list of array-like
        Centring vectors as numerator pairs over DEN. ``[[0, 0]]`` for a
        primitive lattice.
    """

    def __init__(self, sym_ops, cen_ops=None):
        self.sym_ops = [op.wrap() for op in sym_ops]
        if cen_ops is None:
            cen_ops = [np.zeros(2, dtype=int)]
        self.cen_ops = [np.mod(np.asarray(c, dtype=int), DEN) for c in cen_ops]
        # Precompute stacked arrays for vectorised evaluation
        self._rots = np.stack([op.rot for op in self.sym_ops])        # (n_ops, 2, 2)
        self._trans = np.stack([op.tran for op in self.sym_ops])      # (n_ops, 2)
        self._cens = np.stack(self.cen_ops)                            # (n_cen, 2)

    # --- construction ----------------------------------------------------
    @classmethod
    def from_generators(cls, generators, centring=None):
        """
        Close a set of generators into a group.

        Parameters
        ----------
        generators : list of Op or str
        centring : list of array-like or str, optional
            Additional centring translations, e.g. ``["1/2,1/2"]``.
        """
        gens = [Op(g) if isinstance(g, str) else g for g in generators]
        cens = [np.zeros(2, dtype=int)]
        for c in centring or []:
            if isinstance(c, str):
                c = Op(f"x+{c.split(',')[0]},y+{c.split(',')[1]}").tran
            cens.append(np.mod(np.asarray(c, dtype=int), DEN))
        cens = _close_translations(cens)

        ops = {Op("x,y")}
        frontier = list(ops)
        while frontier:
            new = []
            for a in frontier:
                for g in gens:
                    for b in (g.combine(a).wrap(), a.combine(g).wrap()):
                        b = _reduce_by_centring(b, cens)
                        if b not in ops:
                            ops.add(b)
                            new.append(b)
            frontier = new
            if len(ops) > 48:
                raise ValueError("Generators do not form a finite plane group")
        return cls(_sort_ops(list(ops)), cens)

    # --- container protocol ----------------------------------------------
    def __iter__(self):
        for cen in self.cen_ops:
            for op in self.sym_ops:
                yield op.add_centering(cen)

    def __len__(self):
        return self.order()

    def __repr__(self):
        return f"<tessellography.GroupOps with {self.order()} ops>"

    def all_ops(self):
        """All operators, including centred copies, as a list."""
        return list(self)

    def order(self):
        """Number of operators in the group modulo lattice translations."""
        return len(self.sym_ops) * len(self.cen_ops)

    def point_group_order(self):
        return len(self.sym_ops)

    def is_centrosymmetric(self):
        """True if the group contains the 2-fold rotation ``-x,-y``.

        In two dimensions inversion through a point *is* the 2-fold rotation,
        so this is equivalent to containing a rotation point of even order.
        """
        return any(np.array_equal(op.rot, -np.eye(2, dtype=int)) for op in self.sym_ops)

    def is_centric(self):
        return self.is_centrosymmetric()

    def is_symmorphic(self):
        """True if every coset contains an operator with no intrinsic translation."""
        from .elements import intrinsic_translation

        def has_pure_rep(op):
            for cen in self.cen_ops:
                t = intrinsic_translation(op.add_centering(cen))
                if not np.any(np.round(t, 8) % 1):
                    return True
            return False
        return all(has_pure_rep(op) for op in self.sym_ops)

    def rot_ops(self):
        """The distinct rotation parts ``R`` of the point group."""
        return [op.rot.copy() for op in self.sym_ops]

    def derive_point_group_ops(self):
        return [Op.from_arrays(op.rot) for op in self.sym_ops]

    def add_inversion(self):
        """Return the group extended by ``-x,-y`` (the Laue/Patterson-like closure)."""
        return GroupOps.from_generators(self.sym_ops + [Op("-x,-y")], self.cen_ops[1:])

    def patterson_group(self):
        """Symmorphic group with the point group plus inversion (translations removed)."""
        rots = [Op.from_arrays(op.rot) for op in self.sym_ops] + [Op("-x,-y")]
        return GroupOps.from_generators(rots, self.cen_ops[1:])

    def find_grid_factors(self):
        """
        Smallest integers ``(fx, fy)`` that a map grid size must be a multiple of
        so that every operator maps grid points onto grid points.
        """
        factors = [1, 1]
        for op in self.all_ops():
            for i in range(2):
                t = int(op.tran[i]) % DEN
                if t:
                    denom = DEN // gcd(t, DEN)
                    factors[i] = factors[i] * denom // gcd(factors[i], denom)
        if self.requires_square_grid():
            f = factors[0] * factors[1] // gcd(factors[0], factors[1])
            factors = [f, f]
        return tuple(factors)

    def requires_square_grid(self):
        """True if some operator mixes x and y so that ``nx == ny`` is required."""
        return any(op.rot[0, 1] != 0 or op.rot[1, 0] != 0 for op in self.sym_ops)

    # --- reflection properties (vectorised) ------------------------------
    def apply_to_hk(self, hk):
        """
        All symmetry-equivalent indices.

        Returns an array of shape ``(n_ops, n, 2)`` (or ``(n_ops, 2)`` for a
        single index), ordered like :attr:`sym_ops`.
        """
        hk, single = _as_hk(hk)
        out = np.einsum("ni,oij->onj", hk, self._rots)
        return out[:, 0] if single else out

    def phase_shifts(self, hk):
        """Phase shifts ``-2 pi h.t`` for every sym op, shape ``(n_ops, n)``."""
        hk, single = _as_hk(hk)
        out = -2.0 * np.pi * (self._trans @ hk.T) / DEN
        return out[:, 0] if single else out

    def is_systematically_absent(self, hk):
        """True for reflections extinguished by centring, glides or screws."""
        hk, single = _as_hk(hk)
        absent = np.any((hk @ self._cens.T) % DEN != 0, axis=1)
        equiv = self.apply_to_hk(hk)                                      # (o, n, 2)
        fixed = np.all(equiv == hk[None], axis=-1)                         # (o, n)
        shifted = (self._trans @ hk.T) % DEN != 0                          # (o, n)
        absent |= np.any(fixed & shifted, axis=0)
        return _maybe_scalar(absent, single)

    def is_reflection_centric(self, hk):
        """True if some operator maps ``h`` onto ``-h``."""
        hk, single = _as_hk(hk)
        equiv = self.apply_to_hk(hk)
        centric = np.any(np.all(equiv == -hk[None], axis=-1), axis=0)
        return _maybe_scalar(centric, single)

    def centric_phase_restriction(self, hk):
        """
        Allowed phase (radians, modulo pi) for centric reflections, NaN for
        acentrics. For an operator with ``hR = -h`` the phase is restricted to
        ``pi h.t`` or ``pi h.t + pi``.
        """
        hk, single = _as_hk(hk)
        equiv = self.apply_to_hk(hk)
        is_minus = np.all(equiv == -hk[None], axis=-1)                     # (o, n)
        op_idx = np.argmax(is_minus, axis=0)
        ht = np.einsum("ni,ni->n", self._trans[op_idx], hk) / DEN
        out = np.where(is_minus.any(0), np.mod(np.pi * ht, np.pi), np.nan)
        return _maybe_scalar(out, single)

    def epsilon_factor_without_centering(self, hk):
        """Number of point-group operators that leave ``h`` unchanged."""
        hk, single = _as_hk(hk)
        equiv = self.apply_to_hk(hk)
        eps = np.sum(np.all(equiv == hk[None], axis=-1), axis=0)
        return _maybe_scalar(eps, single)

    def epsilon_factor(self, hk):
        """Epsilon including the centring multiplicity (gemmi convention)."""
        return self.epsilon_factor_without_centering(hk) * len(self.cen_ops)

    def multiplicity(self, hk, anomalous=False):
        """Number of distinct indices in the orbit of ``h`` (Friedel mates included unless anomalous)."""
        hk, single = _as_hk(hk)
        equiv = self.apply_to_hk(hk)
        if not anomalous:
            equiv = np.concatenate((equiv, -equiv), axis=0)
        counts = np.array([len({tuple(e) for e in equiv[:, i]}) for i in range(hk.shape[0])])
        return _maybe_scalar(counts, single)


def _close_translations(cens):
    """Close a set of centring vectors under addition modulo DEN."""
    out = {tuple(np.mod(c, DEN)) for c in cens}
    changed = True
    while changed:
        changed = False
        for a in list(out):
            for b in list(out):
                c = tuple(np.mod(np.add(a, b), DEN))
                if c not in out:
                    out.add(c)
                    changed = True
    return [np.array(c, dtype=int) for c in sorted(out)]


def _reduce_by_centring(op, cens):
    """Pick a canonical representative of ``op`` modulo centring translations."""
    candidates = [op.add_centering(c) for c in cens]
    return min(candidates, key=lambda o: (tuple(o.tran),))


def _sort_ops(ops):
    """Sort ops into a deterministic order: identity first, then by type and matrix."""
    def key(op):
        typ = op.rot_type()
        order = {1: 0, 2: 1, 3: 2, 4: 3, 6: 4, -1: 5}[typ]
        return (not op.is_pure_translation(), order, tuple(-op.rot.flatten()), tuple(op.tran))
    return sorted(ops, key=key)
