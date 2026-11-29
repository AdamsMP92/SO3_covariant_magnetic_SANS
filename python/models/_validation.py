"""Shared checks for numerical inputs, without changing their normalization."""

import numpy as np


def finite_array(value, name, *, real=False):
    if real and np.iscomplexobj(value):
        raise ValueError(f"{name} must be real.")
    array = np.asarray(value, dtype=float if real else None)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite.")
    return array


def vector_array(value, name):
    array = finite_array(value, name, real=True)
    if array.shape[-1:] != (3,):
        raise ValueError(f"{name} must have shape (..., 3).")
    return array


def affine_parameters(m0, m1, R):
    m0 = finite_array(m0, "m0", real=True)
    m1 = finite_array(m1, "m1", real=True)
    if m0.shape != (3,) or m1.shape != (3, 3):
        raise ValueError("m0 and m1 must have shapes (3,) and (3, 3).")
    radius = finite_array(R, "R", real=True)
    if radius.shape != () or radius <= 0:
        raise ValueError("R must be a finite, positive scalar.")
    return m0, m1, float(radius)


def integer_count(value, name, minimum):
    if (not isinstance(value, (int, np.integer))
            or isinstance(value, (bool, np.bool_)) or value < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}.")
