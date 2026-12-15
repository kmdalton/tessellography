"""
Reciprocal-space asymmetric units for the six plane Laue classes.
"""
import numpy as np

# Each rule takes integer arrays h, k and returns a boolean mask.
_RULES = {
    # Friedel pairs only: half plane
    "2": lambda h, k: (h > 0) | ((h == 0) & (k >= 0)),
    # quadrant
    "2mm": lambda h, k: (h >= 0) & (k >= 0),
    # 90 degree wedge between a* (included) and b* (excluded)
    "4": lambda h, k: ((h > 0) & (k >= 0)) | ((h == 0) & (k == 0)),
    # 45 degree wedge
    "4mm": lambda h, k: (h >= k) & (k >= 0),
    # 60 degree wedge between a* (included) and b* (excluded); a*, b* at 60 degrees
    "6": lambda h, k: ((h > 0) & (k >= 0)) | ((h == 0) & (k == 0)),
    # 30 degree wedge
    "6mm": lambda h, k: (h >= k) & (k >= 0),
}

_DESCRIPTIONS = {
    "2": "h>0 or (h=0 and k>=0)",
    "2mm": "h>=0 and k>=0",
    "4": "h>0 and k>=0, or h=k=0",
    "4mm": "h>=k>=0",
    "6": "h>0 and k>=0, or h=k=0",
    "6mm": "h>=k>=0",
}


class ReciprocalAsu:
    """
    Reciprocal asymmetric unit of a plane group, modelled on ``gemmi.ReciprocalAsu``.

    Parameters
    ----------
    planegroup : PlaneGroup
    """

    def __init__(self, planegroup):
        self.planegroup = planegroup
        self.laue = planegroup.laue_str()
        self._rule = _RULES[self.laue]
        self._ops = planegroup.operations()

    def __repr__(self):
        return f"<tessellography.ReciprocalAsu {self.laue}: {self.condition_str()}>"

    def condition_str(self):
        """Human-readable ASU condition."""
        return _DESCRIPTIONS[self.laue]

    def is_in(self, hk):
        """True for indices inside the ASU. Accepts ``(2,)`` or ``(n, 2)``."""
        hk = np.asarray(hk, dtype=int)
        out = self._rule(hk[..., 0], hk[..., 1])
        return bool(out) if hk.ndim == 1 else out

    def to_asu(self, hk):
        """
        Map indices into the ASU.

        Returns
        -------
        hk_asu : np.ndarray
            ASU indices, same shape as ``hk``.
        isym : np.ndarray
            MTZ-style symmetry code: ``2*i + 1`` if ``hk_asu = hk R_i`` and
            ``2*i + 2`` if ``hk_asu = -hk R_i`` (Friedel mate), where ``i``
            indexes ``planegroup.operations().sym_ops``.
        """
        hk = np.asarray(hk, dtype=int)
        single = hk.ndim == 1
        hk2 = np.atleast_2d(hk)
        equiv = self._ops.apply_to_hk(hk2)                       # (o, n, 2)
        cands = np.concatenate((equiv, -equiv), axis=0)          # plus first, then minus
        inside = self._rule(cands[..., 0], cands[..., 1])        # (2o, n)
        if not np.all(inside.any(0)):
            raise RuntimeError("ASU rule does not cover every orbit; this is a bug")
        idx = np.argmax(inside, axis=0)
        hk_asu = cands[idx, np.arange(hk2.shape[0])]
        n_ops = equiv.shape[0]
        isym = np.where(idx < n_ops, 2 * idx + 1, 2 * (idx - n_ops) + 2)
        if single:
            return hk_asu[0], int(isym[0])
        return hk_asu, isym

    def from_asu(self, hk_asu, isym):
        """Invert :meth:`to_asu`: recover observed indices from ASU indices and isym."""
        hk_asu = np.atleast_2d(np.asarray(hk_asu, dtype=int))
        isym = np.atleast_1d(np.asarray(isym, dtype=int))
        op_idx = (isym - 1) // 2
        sign = np.where(isym % 2 == 1, 1, -1)
        rots = self._ops._rots[op_idx]                           # (n, 2, 2)
        # hk_asu = s * h R  ->  h = s * hk_asu R^-1
        rinv = np.round(np.linalg.inv(rots)).astype(int)
        return sign[:, None] * np.einsum("ni,nij->nj", hk_asu, rinv)
