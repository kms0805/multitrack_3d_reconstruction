"""3D reconstruction utilities: coordinate conversions and triangulation.

Reference: https://github.com/alyssaq/3Dreconstruction
"""
import numpy as np


def cart2hom(arr):
    """Convert Cartesian to homogeneous coordinates by appending a row of 1s.

    :param arr: array of shape (num_dimension x num_points)
    :returns: array of shape ((num_dimension+1) x num_points)
    """
    if arr.ndim == 1:
        return np.hstack([arr, 1])
    return np.asarray(np.vstack([arr, np.ones(arr.shape[1])]))


def hom2cart(arr):
    """Convert homogeneous to Cartesian by dividing each row by the last row.

    :param arr: array of shape (num_dimension x num_points)
    :returns: array of shape ((num_dimension-1) x num_points)
    """
    num_rows = len(arr)
    if num_rows == 1 or arr.ndim == 1:
        return arr
    return np.asarray(arr[:num_rows - 1] / arr[num_rows - 1])


def linear_triangulation(p1, p2, m1, m2):
    """Linear triangulation (Hartley ch 12.2 pg 312) to find 3D point X
    where p1 = m1 * X and p2 = m2 * X. Solve AX = 0.

    :param p1, p2: 2D points in homogeneous coordinates. Shape (3 x n)
    :param m1, m2: Camera matrices. Shape (3 x 4)
    :returns: 4 x n homogeneous 3D triangulated points
    """
    num_points = p1.shape[1]
    res = np.ones((4, num_points))

    for i in range(num_points):
        A = np.asarray([
            (p1[0, i] * m1[2, :] - m1[0, :]),
            (p1[1, i] * m1[2, :] - m1[1, :]),
            (p2[0, i] * m2[2, :] - m2[0, :]),
            (p2[1, i] * m2[2, :] - m2[1, :])
        ])
        _, _, V = np.linalg.svd(A)
        X = V[-1, :4]
        res[:, i] = X / X[3]

    return res


def skew(x):
    """Create a skew symmetric matrix from a 3D vector.

    Property: np.cross(A, v) == np.dot(x, v)
    :param x: 3D vector
    :returns: 3 x 3 skew symmetric matrix
    """
    return np.array([
        [0, -x[2], x[1]],
        [x[2], 0, -x[0]],
        [-x[1], x[0], 0]
    ])


def compute_epipole(F):
    """Compute the (right) epipole from a fundamental matrix F.

    Use with F.T for left epipole.
    """
    U, S, V = np.linalg.svd(F)
    e = V[-1]
    return e / e[2]


def compute_P_from_fundamental(F):
    """Compute the second camera matrix (assuming P1 = [I 0]) from a fundamental matrix."""
    e = compute_epipole(F.T)  # left epipole
    Te = skew(e)
    return np.vstack((np.dot(Te, F.T).T, e)).T
