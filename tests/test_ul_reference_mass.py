"""Inertia on the updated Lagrangian mesh integrates the reference mass."""

import numpy as np
import pytest

import fedoo as fd

DENSITY = 2.0
STRETCH = (1.3, 0.9, 1.2)


def _system(
    space,
    nlgeom,
    dynamic,
    stretched=True,
    *,
    elm_type="quad4",
    n_elm_gp=None,
    density=DENSITY,
    separate_mass=False,
):
    fd.Assembly.delete_memory()
    fd.ModelingSpace(space)
    if space == "3D":
        mesh = fd.mesh.box_mesh(nx=3, ny=3, nz=3, elm_type="hex8")
    else:
        mesh = fd.mesh.rectangle_mesh(nx=3, ny=3, x_min=1, x_max=2, elm_type=elm_type)
    law = fd.constitutivelaw.ElasticIsotrop(100, 0.2)
    law.set_density(density)
    weakform = fd.weakform.StressEquilibrium(law, nlgeom=nlgeom)
    if dynamic and n_elm_gp is not None and not separate_mass:
        inertia = fd.weakform.Inertia(density, space=weakform.space)
        inertia.assembly_options["n_elm_gp"] = n_elm_gp
        weakform.set_inertia(inertia)
    assembly = fd.Assembly.create(weakform, mesh, n_elm_gp=n_elm_gp)
    pb = fd.problem.NonLinear(assembly)
    pb.set_solver("direct_scipy")
    if dynamic:
        pb.set_time_integrator(fd.time.SECOND_ORDER, fd.time.Newmark())
    pb.initialize()
    pb.dtime = 0.2
    pb.set_start()
    trial = np.zeros(pb.n_dof)
    n = mesh.n_nodes
    if stretched:
        for i, stretch in enumerate(STRETCH[: mesh.ndim]):
            trial[i * n : (i + 1) * n] = (stretch - 1) * mesh.nodes[:, i]
    pb._dU = trial
    pb.update()
    current = pb.assembly.current
    return current.get_global_matrix().toarray()[:n, :n], current.get_global_vector()


def _mass(space, nlgeom, stretched=True):
    """Total mass in the Newmark system (beta = 1/4): M / (beta dt^2)."""
    stiffness, _ = _system(space, nlgeom, False, stretched)
    dynamic, _ = _system(space, nlgeom, True, stretched)
    return (dynamic - stiffness).sum() * 0.25 * 0.2**2


@pytest.mark.parametrize("space, reference_mass", [("3D", 2.0), ("2Dplane", 2.0)])
@pytest.mark.parametrize("nlgeom", ["TL", "UL"])
def test_mass_does_not_follow_the_volume(space, reference_mass, nlgeom):
    np.testing.assert_allclose(_mass(space, nlgeom), reference_mass, rtol=1e-12)


def test_axisymmetric_mass_does_not_follow_the_volume():
    # ring 1 <= r <= 2 of unit height: rho * pi * (2^2 - 1^2)
    reference_mass = DENSITY * np.pi * 3
    np.testing.assert_allclose(
        _mass("2Daxi", "UL", stretched=False), reference_mass, rtol=1e-12
    )
    np.testing.assert_allclose(_mass("2Daxi", "UL"), reference_mass, rtol=1e-12)


@pytest.mark.parametrize(
    "elm_type,n_elm_gp,density,separate_mass",
    [
        pytest.param("tri3", 4, DENSITY, False, id="signed-weights"),
        pytest.param("quad4", 4, np.arange(1.0, 5.0), False, id="element-density"),
        pytest.param("quad4", 9, DENSITY, False, id="nondefault-quadrature"),
        pytest.param("tri3", 1, DENSITY, True, id="separate-mass"),
    ],
)
def test_mass_and_inertial_force_match_tl(elm_type, n_elm_gp, density, separate_mass):
    options = dict(
        elm_type=elm_type,
        n_elm_gp=n_elm_gp,
        density=density,
        separate_mass=separate_mass,
    )
    inertia = {}
    for nlgeom in ("TL", "UL"):
        stiffness, internal_force = _system("2Dplane", nlgeom, False, **options)
        tangent, residual = _system("2Dplane", nlgeom, True, **options)
        inertia[nlgeom] = tangent - stiffness, residual - internal_force

    reference_matrix, reference_force = inertia["TL"]
    matrix, force = inertia["UL"]
    assert np.linalg.norm(reference_force) > 0
    np.testing.assert_allclose(matrix, reference_matrix, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(force, reference_force, rtol=1e-12, atol=1e-12)


def _shell_system(dynamic, stretched):
    fd.Assembly.delete_memory()
    space = fd.ModelingSpace("3D")
    mesh = fd.mesh.rectangle_mesh(3, 3, 0, 1, 0, 1, "quad4", ndim=3)
    material = fd.constitutivelaw.ElasticIsotrop(100, 0.2)
    material.set_density(DENSITY)
    law = fd.constitutivelaw.ShellHomogeneous(material, 0.1)
    wf = fd.weakform.PlateEquilibrium(law, nlgeom="UL", space=space)
    assembly = fd.Assembly.create(wf, mesh)
    pb = fd.problem.NonLinear(assembly, nlgeom="UL")
    pb.set_solver("direct_scipy")
    if dynamic:
        pb.set_time_integrator(fd.time.SECOND_ORDER, fd.time.Newmark())
    nodes = np.arange(mesh.n_nodes)
    pb.bc.add("Dirichlet", nodes, ["DispZ", "Rot"], 0)
    for i, stretch in enumerate(STRETCH[:2] if stretched else (1, 1)):
        pb.bc.add(
            "Dirichlet", nodes, "Disp" + "XY"[i], (stretch - 1) * mesh.nodes[:, i]
        )
    # two steps: the last matrix is assembled on a stretched mesh
    pb.nlsolve(dt=0.2, tmax=0.4, update_dt=False, print_info=0)
    return assembly.current.get_global_matrix().toarray()


def _shell_masses(stretched):
    """Translational and rotary (RotX) inertia blocks of the dynamic system."""
    n = 16
    inertia = _shell_system(True, stretched) - _shell_system(False, stretched)
    rotary = slice(3 * n, 4 * n)
    return inertia[:n, :n].sum(), inertia[rotary, rotary].sum()


def test_shell_translational_and_rotary_mass_do_not_follow_the_area():
    np.testing.assert_allclose(_shell_masses(True), _shell_masses(False), rtol=1e-12)
