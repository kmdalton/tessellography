"""
Geometric interpretation of plane symmetry operators: rotation points,
mirror lines and glide lines.
"""
import numpy as np


def intrinsic_translation(op):
    """
    Intrinsic (glide) part of an operator's translation, as fractions.

    For an operator of order ``n`` this is ``(1/n) sum_k R^k t``. It vanishes
    for rotations and is the glide vector for reflections.
    """
    n = op.rot_order()
    t = op.translation
    acc = np.zeros(2)
    m = np.eye(2)
    for _ in range(n):
        acc += m @ t
        m = op.rot @ m
    return acc / n
