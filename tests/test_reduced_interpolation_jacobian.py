import numpy as np
import pytest

import fedoo as fd
from fedoo.lib_elements import element_base
from fedoo.lib_elements.element_list import get_element


@pytest.mark.parametrize("use_numba", [False, True], ids=["numpy", "numba"])
def test_3x3_jacobian_guard_uses_lapack_only_for_flagged_matrices(
    monkeypatch, use_numba
):
    if use_numba:
        pytest.importorskip("numba")
    else:
        monkeypatch.setattr(element_base, "_KERNELS", [None, None])

    nearly_singular = np.ones((3, 3))
    nearly_singular[1, 1] += 2e-8
    nearly_singular[2, 2] += 2e-8
    regular = np.diag([1.0, 0.5, 2.0])
    jacobians = np.stack(
        [regular * 1e-50, nearly_singular, regular * 1e50, nearly_singular * 1e-8]
    )[::-1]
    expected_fallback = jacobians[::2]
    det, inv = np.linalg.det, np.linalg.inv
    expected_det, expected_inv = det(jacobians), inv(jacobians)
    calls = []

    def checked_det(a):
        np.testing.assert_array_equal(a, expected_fallback)
        calls.append("det")
        return det(a)

    def checked_inv(a):
        np.testing.assert_array_equal(a, expected_fallback)
        calls.append("inv")
        return inv(a)

    with monkeypatch.context() as patch:
        patch.setattr(np.linalg, "det", checked_det)
        patch.setattr(np.linalg, "inv", checked_inv)
        np.testing.assert_allclose(
            element_base._small_det(jacobians), expected_det, rtol=2e-13, atol=0
        )
        np.testing.assert_allclose(
            element_base._small_inv(jacobians), expected_inv, rtol=2e-13, atol=0
        )
    assert calls == ["det", "inv"]

    singular = np.ones((3, 3))
    assert element_base._small_det(singular) == 0
    with pytest.raises(np.linalg.LinAlgError):
        element_base._small_inv(singular)


DISTORTED_ELEMENTS = [
    (
        "2Dplane",
        "quad4",
        "quad4r",
        "quad4sri",
        np.array(
            [
                [0.0, 0.0],
                [2.0, 0.0],
                [2.6, 1.2],
                [-0.2, 1.0],
            ]
        ),
    ),
    (
        "3D",
        "hex8",
        "hex8r",
        "hex8sri",
        np.array(
            [
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.2, 1.1, 0.0],
                [-0.1, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [2.1, -0.1, 1.1],
                [2.5, 1.2, 1.4],
                [-0.2, 1.1, 0.9],
            ]
        ),
    ),
]


@pytest.mark.parametrize(
    "dimension,mesh_elm,reduced_elm,assembly_elm,nodes", DISTORTED_ELEMENTS
)
def test_reduced_solid_operator_uses_center_jacobian(
    dimension, mesh_elm, reduced_elm, assembly_elm, nodes
):
    fd.Assembly.delete_memory()
    space = fd.ModelingSpace(dimension)
    mesh = fd.Mesh(
        nodes,
        np.array([np.arange(len(nodes))]),
        mesh_elm,
        register_name=False,
    )
    material = fd.constitutivelaw.ElasticIsotrop(1000.0, 0.3)
    weakform = fd.weakform.StressEquilibrium(
        material, space=space, incompressibility="sri"
    )
    assembly = fd.Assembly.create(weakform, mesh)
    fd.problem.Linear(assembly)
    assembly.compute_elementary_operators()

    assert assembly.elm_type == assembly_elm
    mesh._compute_gaussian_quadrature_mat(1)
    center_inverse_jacobian = mesh._elm_interpolation[1].inv_jacobian_matrix[0, 0]
    center_natural_derivative = get_element(reduced_elm)(
        assembly.n_elm_gp
    ).shape_function_derivative_gp[0]
    expected_derivative = center_inverse_jacobian @ center_natural_derivative

    coordinates = ("X", "Y", "Z")[: space.ndim]
    reduced_variable = "_DispX"
    full_variable = "DispX"
    for direction, coordinate in enumerate(coordinates):
        reduced_derivative = space.derivative(reduced_variable, coordinate).op[0]
        reduced_operator = assembly._get_elementary_operator(reduced_derivative)[
            0
        ].toarray()
        expected_operator = np.tile(
            expected_derivative[direction], (assembly.n_elm_gp, 1)
        )
        assert np.allclose(reduced_operator, expected_operator)

        full_derivative = space.derivative(full_variable, coordinate).op[0]
        full_operator = assembly._get_elementary_operator(full_derivative)[0].toarray()
        assert not np.allclose(full_operator, expected_operator)


def test_reduced_shell_operator_uses_center_jacobian():
    fd.Assembly.delete_memory()
    space = fd.ModelingSpace("3D")
    nodes = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.6, 1.2, 0.0],
            [-0.2, 1.0, 0.0],
        ]
    )
    mesh = fd.Mesh(
        nodes,
        np.array([[0, 1, 2, 3]]),
        "quad4",
        ndim=3,
        register_name=False,
    )
    material = fd.constitutivelaw.ElasticIsotrop(1000.0, 0.3)
    shell = fd.constitutivelaw.ShellHomogeneous(material, 0.1)
    weakform = fd.weakform.PlateEquilibrium(shell, space=space)
    assembly = fd.Assembly.create(weakform, mesh, elm_type="pquad4sri")
    assembly.compute_elementary_operators()

    mesh._compute_gaussian_quadrature_mat(1, assembly._element_local_frame)
    center_inverse_jacobian = mesh._elm_interpolation[1].inv_jacobian_matrix[0, 0]
    center_natural_derivative = get_element("quad4r")(
        assembly.n_elm_gp
    ).shape_function_derivative_gp[0]
    expected_x_derivative = (center_inverse_jacobian @ center_natural_derivative)[0]

    reduced_derivative = space.derivative("_DispZ", "X").op[0]
    reduced_operator = assembly._get_elementary_operator(reduced_derivative)[
        0
    ].toarray()
    expected_operator = np.tile(expected_x_derivative, (assembly.n_elm_gp, 1))
    assert np.allclose(reduced_operator, expected_operator)

    full_derivative = space.derivative("DispZ", "X").op[0]
    full_operator = assembly._get_elementary_operator(full_derivative)[0].toarray()
    assert not np.allclose(full_operator, expected_operator)
