import numpy as np
import pytest
from scipy import sparse

import fedoo as fd
from fedoo.core.matrix import as_global_csr
from fedoo.time.common import build_storage_assembly


def _assembly_with_damping(mesh, young_modulus, density, alpha, beta):
    material = fd.constitutivelaw.ElasticIsotrop(young_modulus, 0.3)
    material.set_density(density)
    weakform = fd.weakform.StressEquilibrium(material)
    weakform.set_damping(alpha=alpha, beta=beta)
    return fd.Assembly.create(weakform, mesh, "quad4")


def _heterogeneous_assembly():
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(nx=3, ny=2, elm_type="quad4")
    assembly_1 = _assembly_with_damping(mesh, 100.0, 2.0, 0.1, 0.01)
    assembly_2 = _assembly_with_damping(mesh, 40.0, 3.0, 0.3, 0.04)
    return mesh, assembly_1, assembly_2


def _expected_damping(storage_data, size, mass_lumping=False):
    expected = sparse.csr_matrix((size, size))
    for group in storage_data.groups:
        damping = group.rayleigh_damping
        mass = as_global_csr(group.storage_assembly.get_global_matrix(), size)
        if mass_lumping:
            mass = sparse.diags(np.asarray(mass.sum(axis=1)).ravel())
        stiffness = as_global_csr(
            group.source_assembly.current.get_global_matrix(), size
        )
        expected += damping.alpha * mass + damping.beta * stiffness
    return expected


def test_iter_leaf_preserves_assembly_sum_hierarchy():
    _, assembly_1, assembly_2 = _heterogeneous_assembly()
    inner = fd.AssemblySum([assembly_1, assembly_2])
    outer = fd.AssemblySum([inner, assembly_1])

    assert outer.list_assembly[0] is inner
    assert list(outer.iter_leaf()) == [assembly_1, assembly_2, assembly_1]

    weakform_sum = assembly_1.weakform + assembly_2.weakform
    assert list(weakform_sum.iter_leaf()) == weakform_sum.list_weakform
    assembly_2.weakform = weakform_sum
    assert list(outer.iter_leaf_weakforms()) == [
        assembly_1.weakform,
        *weakform_sum.list_weakform,
        assembly_1.weakform,
    ]


@pytest.mark.parametrize("structure", ["beam", "shell"])
def test_combined_elements_keep_structural_interpolation_for_inertia(structure):
    fd.ModelingSpace("3D")
    material = fd.constitutivelaw.ElasticIsotrop(1200, 0.25)
    material.set_density(2.0)
    if structure == "beam":
        mesh = fd.Mesh(
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), np.array([[0, 1]]), "lin2"
        )
        section = fd.constitutivelaw.BeamCircular(material, 0.02)
        weakform = fd.weakform.BeamEquilibrium(section)
        expected_type = "beam"
    else:
        mesh = fd.mesh.rectangle_mesh(2, 2, 0, 1, 0, 1, "quad4", ndim=3)
        section = fd.constitutivelaw.ShellHomogeneous(material, 0.05)
        weakform = fd.weakform.PlateEquilibrium(section)
        expected_type = "pquad4mitc"
    assembly = fd.Assembly.create(weakform, mesh)

    storage = build_storage_assembly(assembly, fd.time.SECOND_ORDER).assembly
    assert isinstance(storage, fd.Assembly)
    assert storage.elm_type == expected_type
    assert storage.n_elm_gp == 4
    assert {type(term) for term in storage.weakform.iter_leaf()} == {
        fd.weakform.Inertia,
        fd.weakform.RotaryInertia,
    }
    assert fd.time.Newmark().compile_assembly(assembly) is assembly


def test_as_global_csr_normalizes_placeholder_and_shape():
    assert as_global_csr(0, 3).shape == (3, 3)
    assert as_global_csr(0, 3).nnz == 0

    matrix = as_global_csr(np.eye(2), 3)
    assert sparse.isspmatrix_csr(matrix)
    assert matrix.shape == (3, 3)
    np.testing.assert_array_equal(matrix.diagonal(), [1.0, 1.0, 0.0])


def test_linear_supports_rayleigh_coefficients_per_assembly_part():
    _, assembly_1, assembly_2 = _heterogeneous_assembly()
    problem = fd.problem.Linear(
        fd.AssemblySum([assembly_1, assembly_2]),
        time_step=0.01,
        integrator=fd.time.Newmark(),
    )
    problem.initialize()

    expected = _expected_damping(problem._dynamic_storage_data, problem.n_dof)
    np.testing.assert_allclose(problem._dynamic_damping.toarray(), expected.toarray())


def test_explicit_supports_rayleigh_coefficients_per_assembly_part():
    _, assembly_1, assembly_2 = _heterogeneous_assembly()
    problem = fd.problem.ExplicitDynamic(
        fd.AssemblySum([assembly_1, assembly_2]),
        time_step=0.01,
        mass_lumping=True,
    )
    problem.initialize()

    expected = _expected_damping(
        problem._storage_data, problem.n_dof, mass_lumping=True
    )
    np.testing.assert_allclose(
        problem._rayleigh_damping_matrix.toarray(), expected.toarray()
    )


def test_conflicting_damping_in_one_leaf_requires_separate_assemblies():
    _, assembly_1, assembly_2 = _heterogeneous_assembly()
    combined_weakform = assembly_1.weakform + assembly_2.weakform
    combined_assembly = fd.Assembly.create(combined_weakform, assembly_1.mesh, "quad4")

    with np.testing.assert_raises_regex(
        NotImplementedError, "separate leaf assemblies"
    ):
        build_storage_assembly(combined_assembly, fd.time.SECOND_ORDER)
