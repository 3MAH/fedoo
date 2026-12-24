"""Dense isoparametric operators for backends that assemble their own matrices."""

import functools
import math
from itertools import product

import numpy as np

from .element_list import get_default_n_gp, get_element
from .hexahedron import Hex8, Hex8r, Hex20, Hex20r
from .quadrangle import Quad4, Quad4r, Quad8, Quad9
from .tetrahedron import Tet4, Tet4r, Tet10, Tet10r
from .triangle import Tri3, Tri3r, Tri6, Tri6r

# Exact verified element classes mapped to (geometry_cls, family, det_J_degree):
#   "const": constant Jacobian (Tri3, Tet4)
#   "tensor": tensor-product Bernstein check on [-1, 1]^ndim
#   "simplex": barycentric simplex Bernstein check
_VERIFIED_ELEMENTS = {
    Tri3: (Tri3, "const", 0),
    Tri3r: (Tri3, "const", 0),
    Tet4: (Tet4, "const", 0),
    Tet4r: (Tet4, "const", 0),
    Quad4: (Quad4, "tensor", 1),
    Quad4r: (Quad4, "tensor", 1),
    Quad8: (Quad8, "tensor", 3),
    Quad9: (Quad9, "tensor", 3),
    Hex8: (Hex8, "tensor", 2),
    Hex8r: (Hex8, "tensor", 2),
    Hex20: (Hex20, "tensor", 5),
    Hex20r: (Hex20, "tensor", 5),
    Tri6: (Tri6, "simplex", 2),
    Tri6r: (Tri6, "simplex", 2),
    Tet10: (Tet10, "simplex", 3),
    Tet10r: (Tet10, "simplex", 3),
}


def _derivatives(geometry, points):
    gradients = np.asarray(geometry().shape_function_derivative(points), dtype=float)
    return gradients.reshape(points.size, -1), len(points)


@functools.lru_cache(maxsize=16)
def _tensor_ops(geometry, dim, degree):
    # Lagrange to Bernstein on each axis, then subdivision at the midpoint.
    powers = range(degree + 1)
    t = np.linspace(-1.0, 1.0, degree + 1)
    u, v = (1 + t) / 2, (1 - t) / 2
    basis = np.column_stack(
        [math.comb(degree, j) * v ** (degree - j) * u**j for j in powers]
    )
    left = np.array([[math.comb(i, j) * 0.5**i for j in powers] for i in powers])
    points = np.array(list(product(t, repeat=dim)))
    corners = (slice(None),) + (slice(None, None, degree),) * dim
    return (
        _derivatives(geometry, points),
        np.linalg.inv(basis),
        corners,
        (left, left[::-1, ::-1]),
    )


@functools.lru_cache(maxsize=8)
def _simplex_ops(geometry, ndim, deg):
    indices = [a for a in product(range(deg + 1), repeat=ndim + 1) if sum(a) == deg]
    bary = np.array(indices, dtype=float) / deg

    def basis(points):
        return np.column_stack(
            [
                math.factorial(deg)
                / math.prod(map(math.factorial, alpha))
                * np.prod(points**alpha, axis=1)
                for alpha in indices
            ]
        )

    l2b = np.linalg.inv(basis(bary))
    corners = tuple(i for i, alpha in enumerate(indices) if max(alpha) == deg)
    # Row i contains the corners of the child next to vertex i.
    vertices = np.eye(ndim + 1)
    mid = (vertices[:, None] + vertices[None, :]) / 2
    children = list(mid)
    if ndim == 2:
        children.append([mid[1, 2], mid[0, 2], mid[0, 1]])
    else:
        # Split the central octahedron around the 03-12 diagonal.
        ring = [mid[0, 1], mid[0, 2], mid[2, 3], mid[1, 3]]
        children.extend(
            [mid[0, 3], mid[1, 2], a, b] for a, b in zip(ring, ring[1:] + ring[:1])
        )
    splits = tuple(l2b @ basis(bary @ child) for child in children)
    return _derivatives(geometry, bary[:, 1:]), l2b, (slice(None), corners), splits


def _det(jac):
    """Signed 2x2 or 3x3 determinants on the last two axes."""
    rows = np.moveaxis(jac, (-2, -1), (0, 1))
    if len(rows) == 2:
        (a, b), (c, d) = rows
        return a * d - b * c
    (a, b, c), (d, e, f), (g, h, i) = rows
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def _require(condition):
    if not condition:
        raise ValueError("Invalid element Jacobian")


def _check_jacobians(jac, determinant):
    """Check relative rank and orientation without underflow on very small cells."""
    row_max = np.max(np.abs(jac), axis=-1, keepdims=True)
    _require(np.isfinite(row_max).all() and np.all(row_max > 0))
    unit = jac / row_max
    signed = determinant(unit)
    scale = np.prod(np.linalg.norm(unit, axis=-1), axis=-1)
    _require(np.all(np.abs(signed) > 1e-12 * scale))
    # A consistently clockwise plane cell is valid. Solids must be positive.
    positive = signed > 0
    _require(
        positive.all() if jac.shape[-1] == 3 else np.all(positive == positive[:, :1])
    )


def _transform(values, matrix, axis):
    return np.moveaxis(np.tensordot(values, matrix, axes=([axis], [1])), -1, axis)


def _check_interior(geometry, family, degree, coords):
    """Certify the determinant sign throughout each cell, including between Gauss points."""
    count, width, dim = coords.shape
    if not count or not degree:
        return
    tensor = family == "tensor"
    operators = _tensor_ops if tensor else _simplex_ops
    (derivatives, samples), transform, corners, splits = operators(
        geometry, dim, degree
    )
    jac = (
        (derivatives @ coords.transpose(1, 0, 2).reshape(width, -1))
        .reshape(samples, dim, count, dim)
        .transpose(2, 0, 1, 3)
    )
    _check_jacobians(jac, _det)
    signed = _det(jac)
    _require(np.isfinite(signed).all() and np.all(signed != 0))
    if dim == 2:
        signed = np.where(signed[:, :1] < 0, -signed, signed)
    _require(np.all(signed > 0))
    coefficients = signed / signed.max(axis=1, keepdims=True)
    if tensor:
        coefficients = coefficients.reshape((count,) + (degree + 1,) * dim)
    axes = tuple(range(1, coefficients.ndim))
    for axis in axes:
        coefficients = _transform(coefficients, transform, axis)
    _require(np.isfinite(coefficients).all())

    # Positive Bernstein coefficients bound the entire polynomial. Only
    # subdivide uncertain cells, rejecting a nonpositive corner immediately.
    for _ in range(6 if tensor else 5):
        for axis in axes:
            coefficients = coefficients[coefficients.min(axis=axes) <= 0]
            if not len(coefficients):
                return
            coefficients = np.concatenate(
                [_transform(coefficients, split, axis) for split in splits]
            )
            _require(np.all(coefficients[corners] > 0))
    _require(np.all(coefficients > 0))


def _resolve_rule(elm_type, n_elm_gp):
    cls = get_element(elm_type)
    if n_elm_gp is None:
        n_elm_gp = getattr(cls, "default_n_gp", None)
        if n_elm_gp is None:
            n_elm_gp = get_default_n_gp(elm_type)
    return cls(n_elm_gp), n_elm_gp


def reference_rule(elm_type, n_elm_gp=None):
    """Return reference gradients (point, direction, node) and quadrature weights.

    Use this small table when a backend computes Jacobians on its own device.
    """
    rule, _ = _resolve_rule(elm_type, n_elm_gp)
    return (
        np.ascontiguousarray(rule.shape_function_derivative_gp, dtype=float),
        np.ascontiguousarray(rule.w_pg, dtype=float),
    )


def element_operators(elm_type, nodes, elements, n_elm_gp=None):
    """Return physical gradients and weights without constructing sparse operators.

    The arrays have axes (point, element, direction, local node) and
    (point, element). Flattening the first two axes gives Fedoo's Gauss-point
    order. Supported continuum families are tri3/tri6, quad4/quad8/quad9,
    tet4/tet10, hex8/hex20 (and their reduced-integration variants). Planar
    cells accept either consistent winding. Solids require positive orientation.
    """
    rule, n_elm_gp = _resolve_rule(elm_type, n_elm_gp)
    spec = _VERIFIED_ELEMENTS.get(type(rule))
    if spec is None:
        raise ValueError(f"Unsupported element type {elm_type!r} for element_operators")
    geom_cls, family, deg = spec
    if isinstance(nodes, np.ma.MaskedArray) or isinstance(elements, np.ma.MaskedArray):
        raise ValueError("Masked arrays are not supported")
    coordinates = np.asarray(nodes, dtype=float)
    cells = np.asarray(elements)
    if (
        coordinates.ndim != 2
        or coordinates.shape[1] not in (2, 3)
        or cells.ndim != 2
        or cells.dtype.kind not in "iu"
        or np.any(cells < 0)
        or np.any(cells >= len(coordinates))
        or np.shape(rule.shape_function_derivative_gp)
        != (n_elm_gp, coordinates.shape[1], cells.shape[1])
    ):
        raise ValueError("Expected 2D or 3D full-dimensional isoparametric elements")
    if n_elm_gp == 1 and type(rule) in (Tri3, Tri3r):
        # Constant gradients. Avoid a dense inverse per cell on large meshes.
        x, y = coordinates[cells.T].transpose(2, 0, 1)
        e1x, e1y = x[1] - x[0], y[1] - y[0]
        e2x, e2y = x[2] - x[0], y[2] - y[0]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            det = e1x * e2y - e1y * e2x
            s1 = np.maximum(np.abs(e1x), np.abs(e1y))
            s2 = np.maximum(np.abs(e2x), np.abs(e2y))
            _require(np.isfinite(det).all() and np.all(det != 0))
            u1x, u1y = e1x / s1, e1y / s1
            u2x, u2y = e2x / s2, e2y / s2
            unit_det = u1x * u2y - u1y * u2x
            unit_scale = np.hypot(u1x, u1y) * np.hypot(u2x, u2y)
            _require(np.all(np.abs(unit_det) > 1e-12 * unit_scale))
            grad = np.empty((2, 3, len(cells)))
            grad[0] = y[1] - y[2], y[2] - y[0], y[0] - y[1]
            grad[1] = x[2] - x[1], x[0] - x[2], x[1] - x[0]
            grad /= det
            weights = (np.abs(det) * 0.5)[None]
        _require(np.isfinite(grad).all() and np.all(weights > 0))
        return grad.transpose(2, 0, 1)[None], weights
    elem_coords = coordinates[cells]
    try:
        rule.compute_jacobian_with_inverse(elem_coords)
    except np.linalg.LinAlgError as error:
        raise ValueError("Singular element Jacobian") from error
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        _require(np.isfinite(rule.detJ).all() and np.all(rule.detJ > 0))
        _check_jacobians(rule.jacobian_matrix, np.linalg.det)
        _check_interior(geom_cls, family, deg, elem_coords)
        gradients = (
            rule.inv_jacobian_matrix @ rule.shape_function_derivative_gp
        ).swapaxes(0, 1)
        weights = (rule.detJ * rule.w_pg).T
        expected_sign = np.sign(rule.w_pg)[:, None]
        total_measure = np.sum(weights, axis=0)
    _require(np.isfinite(gradients).all() and np.isfinite(weights).all())
    _require(np.isfinite(total_measure).all() and np.all(total_measure > 0))
    _require(np.all(np.sign(weights) == expected_sign))
    return gradients, weights
