"""Stress and inertia can use independent quadrature rules."""

import numpy as np
import pytest

import fedoo as fd
from fedoo.lib_elements import get_default_n_gp
from fedoo.time.common import build_storage_assembly


def _tet4_mesh():
    # two tetrahedra sharing a face
    nodes = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ]
    )
    elements = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    return fd.Mesh(nodes, elements, "tet4")


@pytest.mark.parametrize(
    "dimension, elm_type, nodes, reduced, stiffness_points, mass_points",
    [
        ("2Dplane", "tri3", [[0, 0], [1, 0], [0, 1]], "", 3, 3),
        ("2Dplane", "tri3", [[0, 0], [1, 0], [0, 1]], "tri3r", 1, 3),
        ("2Daxi", "tri3", [[1, 0], [2, 0], [1, 1]], "", 3, 3),
        ("3D", "tet4", [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], "", 4, 4),
        ("3D", "tet4", [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], "tet4r", 1, 4),
    ],
)
def test_simplex_quadrature_defaults(
    dimension, elm_type, nodes, reduced, stiffness_points, mass_points
):
    """Full rule by default, reduced one with the ``r`` element; full mass."""
    fd.ModelingSpace(dimension)
    mesh = fd.Mesh(np.array(nodes, dtype=float), np.arange(len(nodes))[None], elm_type)
    material = fd.constitutivelaw.ElasticIsotrop(1e5, 0.3)
    material.set_density(1000.0)
    wf = fd.weakform.StressEquilibrium(material)
    assembly = fd.Assembly.create(wf, mesh, elm_type=reduced)
    assert assembly.n_elm_gp == stiffness_points
    assert get_default_n_gp(elm_type) == mass_points
    storage = build_storage_assembly(assembly, fd.time.SECOND_ORDER)
    assert storage.assembly.n_elm_gp == mass_points


@pytest.mark.parametrize(
    "dimension, reduced, stiffness_points",
    [("2Dplane", "", 7), ("2Dplane", "tri6r", 3), ("2Daxi", "", 7)],
)
def test_tri6_defaults(dimension, reduced, stiffness_points):
    fd.ModelingSpace(dimension)
    mesh = fd.Mesh(
        np.array([[1.0, 0.0], [2.0, 0.0], [1.0, 1.0]]),
        np.array([[0, 1, 2]]),
        "tri3",
    )
    mesh = fd.mesh.change_elm_type(mesh, "tri6")
    material = fd.constitutivelaw.ElasticIsotrop(1e5, 0.3)
    material.set_density(1000.0)
    assembly = fd.Assembly.create(
        fd.weakform.StressEquilibrium(material), mesh, elm_type=reduced
    )
    assert assembly.n_elm_gp == stiffness_points
    mass = build_storage_assembly(assembly, fd.time.SECOND_ORDER).assembly
    assert (mass.elm_type, mass.n_elm_gp) == ("tri6", 7)


def test_tet10_defaults():
    fd.ModelingSpace("3D")
    mesh = fd.mesh.change_elm_type(_tet4_mesh(), "tet10")
    material = fd.constitutivelaw.ElasticIsotrop(1e5, 0.3)
    material.set_density(1000.0)
    wf = fd.weakform.StressEquilibrium(material)
    assembly = fd.Assembly.create(wf, mesh)
    assert assembly.n_elm_gp == 15
    assert fd.time.Newmark().compile_assembly(assembly) is assembly
    # reduced stiffness with the tet10r element, full mass on the mesh element
    assembly = fd.Assembly.create(wf, mesh, elm_type="tet10r")
    assert assembly.n_elm_gp == 4
    mass, stiffness = fd.time.Newmark().compile_assembly(assembly).list_assembly
    assert stiffness is assembly
    assert (mass.elm_type, mass.n_elm_gp) == ("tet10", 15)


def test_generic_quadrature_option_is_honored_on_a_simplex():
    fd.ModelingSpace("3D")
    mesh = fd.mesh.change_elm_type(_tet4_mesh(), "tet10")
    wf = fd.weakform.StressEquilibrium(fd.constitutivelaw.ElasticIsotrop(1e5, 0.3))
    wf.assembly_options["n_elm_gp"] = 4
    assert fd.Assembly.create(wf, mesh).n_elm_gp == 4


@pytest.mark.parametrize("elm_type, reduced", [("tet4", "tet4r"), ("tet10", "tet10r")])
def test_reduced_tetrahedron_has_the_stiffness_of_the_full_one(elm_type, reduced):
    """Exact for linear elasticity on straight-sided elements."""
    fd.ModelingSpace("3D")
    mesh = _tet4_mesh()
    if elm_type == "tet10":
        mesh = fd.mesh.change_elm_type(mesh, "tet10")
    matrices = []
    for name in ("", reduced):
        wf = fd.weakform.StressEquilibrium(fd.constitutivelaw.ElasticIsotrop(1e5, 0.3))
        assembly = fd.Assembly.create(wf, mesh, elm_type=name)
        fd.problem.NonLinear(assembly).initialize()
        matrices.append(assembly.get_global_matrix().toarray())
    np.testing.assert_allclose(
        matrices[1], matrices[0], atol=1e-9 * abs(matrices[0]).max()
    )


def _dynamic_assembly(
    storage=None, damping=False, n_elm_gp=None, new_space=True, elm_type=""
):
    if new_space:
        fd.ModelingSpace("3D")
    material = fd.constitutivelaw.ElasticIsotrop(1e5, 0.3)
    material.set_density(1000.0)
    weakform = fd.weakform.StressEquilibrium(material)
    if storage is not None:
        weakform.set_inertia(storage)
    if damping:
        weakform.set_damping(alpha=0.5, beta=1e-4)
    return fd.Assembly.create(
        weakform, _tet4_mesh(), elm_type=elm_type, n_elm_gp=n_elm_gp
    )


def test_stiffness_override_does_not_change_the_mass_rule():
    assembly = _dynamic_assembly(n_elm_gp=5)
    mass, stiffness = fd.time.Newmark().compile_assembly(assembly).list_assembly
    assert stiffness.n_elm_gp == 5
    assert mass.n_elm_gp == 4


def test_matching_quadratures_share_the_assembly():
    assembly = _dynamic_assembly(n_elm_gp=4)
    assert fd.time.Newmark().compile_assembly(assembly) is assembly


def test_explicit_inertia_override():
    fd.ModelingSpace("3D")
    inertia = fd.weakform.Inertia(1000.0)
    inertia.assembly_options.set("n_elm_gp", 5, "tet4")
    assembly = _dynamic_assembly(inertia, new_space=False)
    mass, stiffness = fd.time.Newmark().compile_assembly(assembly).list_assembly
    assert stiffness.n_elm_gp == 4
    assert mass.n_elm_gp == 5


def test_legacy_implicit_dynamic_keeps_the_full_shared_rule():
    fd.ModelingSpace("3D")
    material = fd.constitutivelaw.ElasticIsotrop(1e5, 0.3)
    wf = fd.weakform.ImplicitDynamic(material, 1000.0)
    assembly = fd.Assembly.create(wf, _tet4_mesh())
    assert isinstance(assembly, fd.Assembly)
    assert assembly.n_elm_gp == 4


def test_storage_is_inserted_before_the_stiffness_in_reload_order():
    assembly = _dynamic_assembly(elm_type="tet4r")
    other = _dynamic_assembly(n_elm_gp=4, new_space=False)
    total = fd.Assembly.sum(assembly, other, reload=[0, 1])
    assert fd.time.Newmark().compile_assembly(total) is total
    mass, stiffness, unsplit = total.list_assembly
    assert stiffness is assembly and unsplit is other
    assert (mass.elm_type, mass.n_elm_gp) == ("tet4", 4)
    assert total._reload == [0, 1, 2]


def test_reduced_integration_weak_form_runs_with_an_implicit_integrator():
    # StressEquilibriumRI: 1-point stiffness + hourglass assembly, whose
    # lookup of the stiffness assembly walks the sum one level deep
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=3, ny=3, nz=3, elm_type="hex8")
    material = fd.constitutivelaw.ElasticIsotrop(1e5, 0.3)
    material.set_density(1000.0)
    assembly = fd.Assembly.create(fd.weakform.StressEquilibriumRI(material), mesh)
    problem = fd.problem.NonLinear(assembly)
    problem.set_time_integrator(fd.time.SECOND_ORDER, fd.time.Newmark())
    problem.bc.add("Dirichlet", mesh.find_nodes("X", mesh.bounding_box.xmin), "Disp", 0)
    problem.bc.add("Neumann", mesh.find_nodes("X", mesh.bounding_box.xmax), "DispZ", 1)
    problem.nlsolve(dt=1e-3, tmax=2e-3, update_dt=False, print_info=0)
    masses = [
        a
        for a in problem.assembly.iter_leaf()
        if (a.elm_type, a.n_elm_gp) == ("hex8", 8)
    ]
    assert len(masses) == 1
    assert np.abs(problem.get_disp()).max() > 0
    implicit_mass = masses[0].get_global_matrix() * (0.25 * problem.dtime**2)
    reference = fd.Assembly.create(fd.weakform.Inertia(1000.0), mesh)
    fd.problem.Linear(reference)
    expected = reference.get_global_matrix()
    assert abs(implicit_mass - expected).max() <= 1e-12 * abs(expected).max()


def test_second_compile_keeps_the_mass():
    assembly = _dynamic_assembly(elm_type="tet4r")
    first = fd.time.Newmark().compile_assembly(assembly)
    second = fd.time.Newmark().compile_assembly(assembly)
    assert second.list_assembly[1] is assembly
    assert second.list_assembly[0] is first.list_assembly[0]


def test_rayleigh_accessor_survives_the_split():
    assembly = _dynamic_assembly(damping=True, elm_type="tet4r")
    compiled = fd.time.Newmark().compile_assembly(assembly)
    assert assembly.weakform.rayleigh_damping == [0.5, 1e-4]
    assembly.weakform.rayleigh_damping = [0.1, 2e-4]
    assert compiled.list_assembly[0].weakform.damping_coef == 0.1


def _tip_history(n_elm_gp, integrator, damping):
    assembly = _dynamic_assembly(damping=damping, n_elm_gp=n_elm_gp)
    problem = fd.problem.NonLinear(assembly)
    problem.set_time_integrator(fd.time.SECOND_ORDER, integrator)
    problem.bc.add("Dirichlet", [0, 1, 2], "Disp", 0)
    problem.bc.add("Neumann", [4], "DispZ", 50.0)
    problem.nlsolve(dt=2e-3, tmax=2e-2, update_dt=False, print_info=0)
    return problem.get_disp().copy(), assembly.sv["Velocity"].copy()


@pytest.mark.parametrize(
    "integrator, damping",
    [
        (fd.time.Newmark, False),
        (fd.time.Newmark, True),
        (lambda: fd.time.GeneralizedAlpha(alpha_m=0.2, alpha_f=0.3), True),
    ],
)
def test_split_mass_gives_the_full_element_response(integrator, damping):
    # small strain, linear elastic: one-point stiffness equals four-point stiffness and both
    # masses use tet4, so the response is the same (state on the user assembly)
    disp_ref, vel_ref = _tip_history(4, integrator(), damping)
    disp, vel = _tip_history(1, integrator(), damping)
    assert np.abs(disp_ref).max() > 0
    assert np.allclose(disp, disp_ref, rtol=1e-8, atol=1e-14)
    assert np.allclose(vel, vel_ref, rtol=1e-8, atol=1e-12)
