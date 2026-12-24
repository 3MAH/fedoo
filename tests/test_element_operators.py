"""Dense element tables must use the same Gauss ordering as sparse assembly."""

import numpy as np
import pytest

import fedoo as fd
from fedoo.lib_elements import get_element
from fedoo.lib_elements.operators import element_operators, reference_rule


@pytest.mark.parametrize("kind", ["tri3", "quad4", "hex8", "hex20", "tet4", "tet10"])
def test_physical_operators(kind):
    rule = get_element(kind)()
    reference = np.asarray(rule.xi_nd)
    width, dim = reference.shape
    count = 1 if kind == "tri3" else rule.n_elm_gp
    nodes = np.vstack([reference, 2 * reference + 5])
    elements = np.arange(2 * width).reshape(2, width)
    grad, weight = element_operators(kind, nodes, elements, count)
    d, w = reference_rule(kind, count)
    np.testing.assert_allclose(grad[:, 0], d, atol=1e-14)
    np.testing.assert_allclose(grad[:, 1], d / 2, atol=1e-14)
    np.testing.assert_allclose(weight, np.column_stack((w, w * 2**dim)), atol=1e-14)

    # A non-affine field on two different cells detects either index transposition.
    fd.ModelingSpace("2Dplane" if dim == 2 else "3D")
    mesh = fd.Mesh(nodes, elements, kind)
    material = fd.constitutivelaw.ElasticIsotrop(1000, 0.3)
    assembly = fd.Assembly.create(
        fd.weakform.StressEquilibrium(material), mesh, n_elm_gp=count
    )
    u = np.random.default_rng(42).normal(size=(dim, len(nodes)))
    cpu = np.asarray(assembly.get_grad_disp(u.ravel(), "GaussPoint"))
    dense = np.einsum("qedn,ien->idqe", grad, u[:, elements])
    np.testing.assert_allclose(dense.reshape(dim, dim, -1), cpu[:dim, :dim], atol=1e-13)


def test_orientation_and_bad_connectivity():
    tri = np.array([[0, 0], [1, 0], [0, 1]])
    cells = np.array([[0, 1, 2], [0, 2, 1]])
    grad, weights = element_operators("tri3", tri, cells, 1)
    np.testing.assert_allclose(grad[0] @ tri[cells], [np.eye(2), np.eye(2)])
    np.testing.assert_allclose(weights, [[0.5, 0.5]])
    for invalid in ([[0, 0, 1]], [[0, 1, -1]], [[0, 1, 3]], [[0, 1]]):
        with pytest.raises(ValueError):
            element_operators("tri3", tri, invalid, 1)
    with pytest.raises(ValueError, match="Jacobian"):
        element_operators("tet4", get_element("tet4")().xi_nd, [[1, 0, 2, 3]])


def test_folded_quad_is_rejected_while_clockwise_quad_succeeds():
    folded = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="Jacobian"):
        element_operators("quad4", folded, [[0, 1, 2, 3]])

    concave = np.array([[0.0, 0.0], [1.0, 0.0], [0.4, 0.4], [0.0, 1.0]])
    for kind, count in (("quad4", 4), ("quad4", 1), ("quad4r", 1)):
        with pytest.raises(ValueError, match="Jacobian"):
            element_operators(kind, concave, [[0, 1, 2, 3]], count)

    cw = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
    grad, weights = element_operators("quad4", cw, [[0, 1, 2, 3]])
    np.testing.assert_allclose(weights.sum(), 1.0, atol=1e-14)
    np.testing.assert_allclose(grad[:, 0] @ cw, np.broadcast_to(np.eye(2), (4, 2, 2)))


def test_folded_hex8_is_rejected():
    xi = np.asarray(get_element("hex8")(8).xi_nd, dtype=float)
    folded = xi.copy()
    folded[6] = [0.0, 0.0, 0.0]
    for kind, count in (("hex8", 8), ("hex8", 1), ("hex8r", 1)):
        with pytest.raises(ValueError, match="Jacobian"):
            element_operators(kind, folded, [[0, 1, 2, 3, 4, 5, 6, 7]], count)

    # Interior fold where all 8 corners and all 8 Gauss points have det J > 0,
    # yet det J(0, 0, 0.4) = -0.03 < 0.
    interior_fold = np.column_stack(
        (
            (1.0 - 2.0 * xi[:, 2]) * xi[:, 0] + 0.1 * xi[:, 1],
            (1.0 - 3.0 * xi[:, 2]) * xi[:, 1] - 0.1 * xi[:, 0],
            xi[:, 2],
        )
    )
    for kind, count in (("hex8", 8), ("hex8", 1), ("hex8r", 1)):
        with pytest.raises(ValueError, match="Jacobian"):
            element_operators(kind, interior_fold, [[0, 1, 2, 3, 4, 5, 6, 7]], count)

    # A valid strongly twisted Hex8 whose initial Bernstein bound is negative
    # is proven positive by subdivision and accepted.
    valid_twist = np.column_stack(
        (
            (1.0 - 2.0 * xi[:, 2]) * xi[:, 0] + 0.25 * xi[:, 1],
            (1.0 - 3.0 * xi[:, 2]) * xi[:, 1] - 0.25 * xi[:, 0],
            xi[:, 2],
        )
    )
    grad, weights = element_operators(
        "hex8", valid_twist, [[0, 1, 2, 3, 4, 5, 6, 7]], 8
    )
    assert np.isfinite(grad).all() and np.all(weights > 0)

    # The same interior-fold mapping applied to Hex20 / Hex20r is also rejected.
    xi20 = np.asarray(get_element("hex20")(27).xi_nd, dtype=float)
    interior_fold20 = np.column_stack(
        (
            (1.0 - 2.0 * xi20[:, 2]) * xi20[:, 0] + 0.1 * xi20[:, 1],
            (1.0 - 3.0 * xi20[:, 2]) * xi20[:, 1] - 0.1 * xi20[:, 0],
            xi20[:, 2],
        )
    )
    conn20 = [list(range(20))]
    for kind, count in (("hex20", 27), ("hex20r", 14)):
        with pytest.raises(ValueError, match="Jacobian"):
            element_operators(kind, interior_fold20, conn20, count)

    valid_twist20 = np.column_stack(
        (
            (1.0 - 2.0 * xi20[:, 2]) * xi20[:, 0] + 0.25 * xi20[:, 1],
            (1.0 - 3.0 * xi20[:, 2]) * xi20[:, 1] - 0.25 * xi20[:, 0],
            xi20[:, 2],
        )
    )
    grad20, weights20 = element_operators("hex20", valid_twist20, conn20, 27)
    assert np.isfinite(grad20).all() and np.all(weights20 > 0)


def test_unsupported_element_families_are_rejected_with_value_error():
    with pytest.raises(ValueError, match="Unsupported element type"):
        element_operators("lin2", np.array([[0.0], [1.0]]), [[0, 1]], 2)
    with pytest.raises(ValueError, match="Unsupported element type"):
        element_operators("wed6", get_element("wed6")().xi_nd, [[0, 1, 2, 3, 4, 5]], 6)
    with pytest.raises(ValueError, match="Unsupported element type"):
        element_operators(
            "tri3bubble",
            np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [5.0, 0.0]]),
            [[0, 1, 2, 3]],
            3,
        )
    with pytest.raises(ValueError, match="Masked"):
        element_operators(
            "tri3",
            np.ma.MaskedArray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            [[0, 1, 2]],
            1,
        )


def test_coplanar_tet_extreme_thin_triangle_and_quad4r_default_quadrature():
    # Exactly coplanar integer tet4/tet4r whose det J rounds to +1e-16 must be rejected,
    # including when a vertex or the full cell is rescaled to 2**-600.
    coplanar = np.array(
        [
            [-1.0, -1.0, 2.0],
            [-3.0, -1.0, -1.0],
            [0.0, 0.0, 0.0],
            [-2.0, 0.0, -3.0],
        ]
    )
    coplanar_node4 = coplanar.copy()
    coplanar_node4[3] *= 2.0**-600
    coplanar_origin = np.array(
        [
            [0.0, 0.0, 0.0],
            [-1.0, -1.0, 2.0],
            [-3.0, -1.0, -1.0],
            np.array([-2.0, 0.0, -3.0]) * (2.0**-600),
        ]
    )
    for bad_tet in (coplanar, coplanar_node4, coplanar_origin, coplanar * (2.0**-600)):
        for kind in ("tet4", "tet4r"):
            with pytest.raises(ValueError, match="Jacobian"):
                element_operators(kind, bad_tet, [[0, 1, 2, 3]])

    # Subnormal-width triangle whose gradients overflow to inf must be rejected.
    thin_tri = np.array([[0.0, 0.0], [1e-310, 0.0], [0.0, 1.0]])
    for kind, count in (("tri3", 1), ("tri3r", 1), ("tri3", 3)):
        with pytest.raises(ValueError, match="Jacobian"):
            element_operators(kind, thin_tri, [[0, 1, 2]], count)

    from fedoo.lib_elements.element_list import get_default_n_gp

    assert get_default_n_gp("quad4r") == 1
    d, w = reference_rule("quad4r")
    assert d.shape == (1, 2, 4) and w.shape == (1,)
    qnodes = np.asarray(get_element("quad4r")(1).xi_nd, dtype=float)
    grad, weights = element_operators("quad4r", qnodes, [[0, 1, 2, 3]])
    assert grad.shape == (1, 1, 2, 4)
    np.testing.assert_allclose(weights, [[4.0]], atol=1e-14)
    fd.ModelingSpace("2Dplane")
    mesh_q4r = fd.Mesh(qnodes, np.array([[0, 1, 2, 3]]), "quad4r")
    asm_q4r = fd.Assembly.create(
        fd.weakform.StressEquilibrium(fd.constitutivelaw.ElasticIsotrop(1e3, 0.3)),
        mesh_q4r,
    )
    assert asm_q4r.n_elm_gp == 1


@pytest.mark.parametrize(
    ("kind", "n_gp", "expected_measure"),
    [
        ("tri3", 4, 0.5),
        ("tri6", 4, 0.5),
        ("tet4", 5, 1.0 / 6.0),
        ("tet10", 5, 1.0 / 6.0),
    ],
)
def test_signed_simplex_quadrature_rules_reproduce_affine_gradients(
    kind, n_gp, expected_measure
):
    rule = get_element(kind)(n_gp)
    nodes = np.asarray(rule.xi_nd, dtype=float)
    dim = nodes.shape[1]
    cells = [list(range(len(nodes)))]
    grad, weights = element_operators(kind, nodes, cells, n_gp)
    assert grad.shape == (n_gp, 1, dim, len(nodes))
    assert np.any(weights < 0.0)
    np.testing.assert_allclose(weights.sum(), expected_measure, atol=1e-14)
    np.testing.assert_allclose(
        grad[:, 0] @ nodes, np.broadcast_to(np.eye(dim), (n_gp, dim, dim)), atol=1e-14
    )


def test_underflowed_signed_tet_quadrature_weights_are_rejected():
    # Affine FP64 tetrahedron whose volume is exactly representable (5e-324):
    # 1-pt rule retains positive measure, whereas 4-pt underflows to all zeros
    # and 5-pt integrates to -5e-324 and must both be rejected.
    tiny_tet = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0**-357, 0.0, 0.0],
            [0.0, 2.0**-357, 0.0],
            [0.0, 0.0, 1.5 * (2.0**-358)],
        ],
        dtype=float,
    )
    grad1, weights1 = element_operators("tet4", tiny_tet, [[0, 1, 2, 3]], 1)
    assert (
        np.isfinite(grad1).all() and weights1.shape == (1, 1) and weights1[0, 0] > 0.0
    )
    for count in (4, 5):
        with pytest.raises(ValueError, match="Jacobian"):
            element_operators("tet4", tiny_tet, [[0, 1, 2, 3]], count)


@pytest.mark.parametrize("kind", ["tri3", "tri3r"])
def test_constant_triangle_gradients_match_full_quadrature(kind):
    nodes = np.array([[0.3, -1.5], [2, 1], [1, 4], [3, 5]])
    cells = np.array([[0, 1, 2], [1, 2, 3]])
    grad, weight = element_operators(kind, nodes, cells, 1)
    full, weights = element_operators("tri3", nodes, cells, 3)
    np.testing.assert_allclose(np.broadcast_to(grad, full.shape), full, atol=1e-14)
    np.testing.assert_allclose(weight[0], weights.sum(axis=0), atol=1e-14)


@pytest.mark.parametrize("kind", ["tri6", "tri6r", "tet10", "tet10r"])
def test_quadratic_simplex_sign_between_gauss_points(kind):
    rule = get_element(kind)()
    reference = np.asarray(rule.xi_nd)
    cells = np.arange(len(reference))[None, :]

    def curved(center_y, radius):
        # The exact determinant is x**2 + y**2 - radius**2 in shifted coordinates.
        x = reference[:, 0] - 0.38
        y = reference[:, 1] - center_y
        nodes = reference.copy()
        nodes[:, 0] = (x**2 - y**2) / 2 + radius * y
        nodes[:, 1] = x * y + radius * x
        return nodes

    folded = curved(0.23, 0.03)
    assert np.all(np.linalg.det(rule.shape_function_derivative_gp @ folded) > 0)
    with pytest.raises(ValueError, match="Jacobian"):
        element_operators(kind, folded, cells)

    # Move the disk outside the cell. Subdivision must recover a positive bound.
    valid = curved(-0.08, 0.03)
    gradients, weights = element_operators(kind, valid, cells)
    identity = np.eye(reference.shape[1])
    np.testing.assert_allclose(
        gradients[:, 0] @ valid,
        np.broadcast_to(identity, (len(weights), *identity.shape)),
        atol=1e-13,
    )
