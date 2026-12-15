"""Small numerical helpers."""
import numpy as np


def col_vector_3D(a, b, c):
    """The column vector ``(a, b, c)``, as a (3, 1) float64 array."""
    return np.array([[float(a)], [float(b)], [float(c)]], dtype=np.float64)
