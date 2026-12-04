"""Finite-strain thermoelasticity, with a reference thermal balance for TL/UL."""

import numpy as np
import pytest

import fedoo as fd


LAWS = {
    # rho, c_p, then the mechanical props, and the number of state variables
    "ELISO": ([1, 2, 100, 0.2, 0.001], 1),
    # axis, EL, ET, nuTL, nuTT, GLT, alphaL, alphaT
    "ELIST": ([1, 2, 1, 150, 100, 0.2, 0.25, 35, 0.001, 0.002], 1),
    # Ex, Ey, Ez, nuxy, nuxz, nuyz, Gxy, Gxz, Gyz, alphax, alphay, alphaz
    "ELORT": (
        [1, 2, 150, 100, 90, 0.2, 0.15, 0.25, 40, 35, 30, 0.001, 0.002, 0.0015],
        1,
    ),
    # E, nu, alpha, sigmaY, k, m
    "EPICP": ([1, 2, 100, 0.2, 0.001, 2.0, 30.0, 0.5], 8),
}


def _model(
    formulation="TL",
    umat="ELISO",
    heat_first=False,
    dynamic=False,
    dimension="3D",
    reference_temperature=300,
    props=None,
):
    fd.ModelingSpace(dimension)
    if dimension == "3D":
        mesh = fd.mesh.box_mesh(nx=2, ny=2, nz=2, elm_type="hex8")
    else:
        mesh = fd.mesh.rectangle_mesh(nx=3, ny=2, elm_type="quad4")
    default, n_statev = LAWS[umat]
    material = fd.constitutivelaw.SimcoonThermoMechanical(
        umat,
        default if props is None else props,
        [[1.2, 0.15, 0], [0.15, 0.8, 0], [0, 0, 0.6]],
        n_statev=n_statev,
        reference_temperature=reference_temperature,
    )
    mechanical = fd.weakform.StressEquilibrium(material, nlgeom=formulation)
    heat = fd.weakform.HeatEquation(material, nlgeom="TL")
    wf = heat + mechanical if heat_first else mechanical + heat
    assembly = fd.Assembly.create(wf, mesh)
    pb = fd.problem.NonLinear(assembly)
    pb.set_solver("direct_scipy")
    pb.set_dof("Temp", 300)
    pb.set_time_integrator(fd.time.FIRST_ORDER, fd.time.BackwardEuler())
    if dynamic:
        pb.set_time_integrator(fd.time.SECOND_ORDER, fd.time.Newmark())
    return pb, assembly, material


def _with_expansion(umat, alpha):
    """Props of a law with its last expansion coefficients replaced."""
    props = list(LAWS[umat][0])
    props[-len(alpha) :] = alpha
    return props


def _trial(pb):
    rng = np.random.default_rng(17)
    trial = np.zeros(pb.n_dof)
    F = np.array([[1.25, 0.22, 0.04], [0.06, 0.92, 0.03], [0.02, 0.07, 1.1]])
    for i, axis in enumerate("XYZ"[: pb.mesh.ndim]):
        values = (
            (F[: pb.mesh.ndim, : pb.mesh.ndim] - np.eye(pb.mesh.ndim)) @ pb.mesh.nodes.T
        )[i]
        values += rng.normal(size=pb.mesh.n_nodes) * 0.005
        rank = pb.space.variable_rank("Disp" + axis)
        trial[rank * pb.mesh.n_nodes : (rank + 1) * pb.mesh.n_nodes] = values
    rank = pb.space.variable_rank("Temp")
    trial[rank * pb.mesh.n_nodes : (rank + 1) * pb.mesh.n_nodes] = (
        4 + 3 * pb.mesh.nodes[:, 0]
    )
    return trial


@pytest.mark.parametrize("formulation", ["TL", "UL"])
@pytest.mark.parametrize("umat", ["ELISO", "ELIST", "ELORT", "EPICP"])
@pytest.mark.parametrize("heat_first", [False, True])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("dimension", ["3D", "2Dplane"])
def test_four_finite_strain_blocks_match_residual_derivatives(
    formulation, umat, heat_first, dynamic, dimension
):
    pb, assembly, _ = _model(formulation, umat, heat_first, dynamic, dimension)
    pb.initialize()
    pb.dtime = 0.2
    pb.set_start()
    trial = _trial(pb)
    pb._dU = trial.copy()
    pb.update()
    if umat == "EPICP":  # the trial state is plastic
        assert np.max(assembly.sv["Statev"][1]) > 1e-3
    tangent = assembly.current.get_global_matrix().copy()
    rank = assembly.space.variable_rank("Temp")
    thermal = np.arange(rank * pb.mesh.n_nodes, (rank + 1) * pb.mesh.n_nodes)
    mechanical = np.setdiff1d(np.arange(pb.n_dof), thermal)
    rng = np.random.default_rng(13)
    for indices in (mechanical, thermal):
        direction = np.zeros(pb.n_dof)
        direction[indices] = rng.normal(size=len(indices))
        h = 1e-6
        pb._dU = trial + h * direction
        pb.update(compute="vector")
        plus = -pb.get_D().copy()
        pb._dU = trial - h * direction
        pb.update(compute="vector")
        minus = -pb.get_D().copy()
        actual, expected = (plus - minus) / (2 * h), tangent @ direction
        for block in (mechanical, thermal):
            np.testing.assert_allclose(
                actual[block], expected[block], rtol=2e-6, atol=2e-6
            )


def _criterion(pb):
    fields = {"Disp": {"atol": 1e-9, "rtol": 1e-9}}
    if "Temp" in pb.space.list_variables():
        fields["Temp"] = {"atol": 1e-9, "rtol": 1e-9}
    pb.set_nr_criterion("Fields", fields=fields)


@pytest.mark.parametrize("formulation", ["TL", "UL"])
@pytest.mark.parametrize("umat", ["ELISO", "ELORT", "EPICP"])
def test_large_stress_free_thermal_expansion(formulation, umat):
    """Logarithmic expansion coefficients: stretches exp(alpha dT), no stress."""
    alpha = np.array([0.008, 0.010, 0.012] if umat == "ELORT" else [0.01] * 3)
    if umat == "ELORT":
        props = _with_expansion(umat, list(alpha))
    else:
        props = list(LAWS[umat][0])
        props[4] = 0.01
    pb, assembly, material = _model(formulation, umat, props=props)
    for axis in "XYZ":
        pb.bc.add("Dirichlet", pb.mesh.find_nodes(axis, 0), "Disp" + axis, 0)
    pb.bc.add("Dirichlet", np.arange(pb.mesh.n_nodes), "Temp", 320, start_value=300)
    _criterion(pb)
    pb.nlsolve(dt=0.1, tmax=0.2, update_dt=False, print_info=0)
    expected = np.expm1(alpha * 20)[:, None] * pb.mesh.nodes.T
    np.testing.assert_allclose(pb.get_disp(), expected, atol=1e-9)
    np.testing.assert_allclose(assembly.sv["Stress"].asarray(), 0, atol=1e-8)


@pytest.mark.parametrize("formulation", ["TL", "UL"])
@pytest.mark.parametrize("dimension", ["3D", "2Dplane"])
def test_adiabatic_finite_extension_and_retry(formulation, dimension):
    rho, c_p, E, nu, alpha = 1, 2, 100, 0.2, 0.01
    pb, assembly, material = _model(
        formulation, dimension=dimension, props=[rho, c_p, E, nu, alpha]
    )
    diagonal = np.array([1.2, 0.9, 1.05])[: pb.mesh.ndim]
    for i, axis in enumerate("XYZ"[: pb.mesh.ndim]):
        pb.bc.add(
            "Dirichlet",
            np.arange(pb.mesh.n_nodes),
            "Disp" + axis,
            (diagonal[i] - 1) * pb.mesh.nodes[:, i],
        )
    _criterion(pb)
    pb.nlsolve(dt=0.2, tmax=0.2, update_dt=False, print_info=0)
    # umat_T keeps the entropy rho c_p ln(T/T0) + alpha tr(stress), with the
    # dual stress of ln U: tr = 3 K (ln J - 3 alpha (T - T0)).
    bulk = E / (3 * (1 - 2 * nu))
    expected = 300.0
    for _ in range(50):  # scalar Newton
        residual = rho * c_p * np.log(expected / 300) + 3 * bulk * alpha * (
            np.log(np.prod(diagonal)) - 3 * alpha * (expected - 300)
        )
        expected -= residual / (rho * c_p / expected - 9 * bulk * alpha**2)
    assert abs(expected - 300) > 1
    np.testing.assert_allclose(pb.get_temp(), expected, atol=1e-9)
    saved_F = assembly.sv["F"].copy()
    saved_stress = assembly.sv["Stress"].asarray().copy()
    pb._dU = np.full(pb.n_dof, 0.02)
    pb.update()
    pb.dtime = 0.05
    pb.to_start()
    np.testing.assert_allclose(assembly.sv["F"], saved_F, atol=1e-12)
    np.testing.assert_allclose(
        assembly.sv["Stress"].asarray(), saved_stress, atol=1e-10
    )
    np.testing.assert_allclose(assembly.sv["HeatSource"], 0, atol=1e-9)


@pytest.mark.parametrize("umat", ["ELISO", "ELIST", "ELORT", "EPICP"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_tl_and_ul_produce_the_same_coupled_system(umat, dynamic):
    systems = []
    for formulation in ("TL", "UL"):
        pb, assembly, _ = _model(formulation, umat, dynamic=dynamic)
        pb.initialize()
        pb.dtime = 0.2
        pb.set_start()
        pb._dU = _trial(pb)
        pb.update()
        systems.append(
            (assembly.current.get_global_matrix().toarray(), pb.get_D().copy())
        )
    for tl, ul in zip(*systems):
        np.testing.assert_allclose(tl, ul, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("formulation", ["TL", "UL"])
def test_reference_mass_is_preserved_at_finite_volume(formulation):
    systems = []
    for dynamic in (False, True):
        pb, assembly, _ = _model(formulation, dynamic=dynamic)
        pb.initialize()
        pb.dtime = 0.2
        pb.set_start()
        pb._dU = _trial(pb)
        pb.update()
        systems.append(assembly.current.get_global_matrix().toarray())
    a0 = 1 / (0.25 * 0.2**2)
    n = pb.mesh.n_nodes
    mass_x = (systems[1][:n, :n] - systems[0][:n, :n]) / a0
    np.testing.assert_allclose(mass_x.sum(), 1, atol=1e-10)


@pytest.mark.parametrize("formulation", ["TL", "UL"])
def test_rigid_rotation_preserves_thermal_history(formulation):
    pb, assembly, _ = _model(formulation, "ELORT")
    F0 = np.array([[1.2, 0.25, 0], [0.05, 0.9, 0], [0, 0, 1.1]])
    for i, axis in enumerate("XYZ"):
        values = ((F0 - np.eye(3)) @ pb.mesh.nodes.T)[i]
        pb.bc.add("Dirichlet", np.arange(pb.mesh.n_nodes), "Disp" + axis, values)
    pb.bc.add("Dirichlet", np.arange(pb.mesh.n_nodes), "Temp", 300)
    _criterion(pb)
    pb.nlsolve(dt=0.2, tmax=0.2, update_dt=False, print_info=0)
    stress = assembly.sv["Stress"].to_tensor().copy()
    angle = 1.1
    R = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ]
    )
    increment = (R @ F0 - F0) @ pb.mesh.nodes.T
    pb._dU = np.zeros(pb.n_dof)
    for i, axis in enumerate("XYZ"):
        rank = pb.space.variable_rank("Disp" + axis)
        pb._dU[rank * pb.mesh.n_nodes : (rank + 1) * pb.mesh.n_nodes] = increment[i]
    pb.update()
    expected = np.einsum("ij,jkn,lk->iln", R, stress, R)
    np.testing.assert_allclose(assembly.sv["Stress"].to_tensor(), expected, atol=1e-9)
    np.testing.assert_allclose(assembly.sv["HeatSource"], 0, atol=1e-9)


@pytest.mark.parametrize("nlgeom", ["TL", None])
def test_heat_only_problem_uses_prescribed_deformation_and_reference_capacity(nlgeom):
    F = np.array([[1.4, 0.2, 0], [0, 0.8, 0], [0, 0, 1.1]])
    k = np.diag([1.2, 0.8, 0.6])
    # material conductivity carried by the rotation: K0 = J U^-1 k U^-1
    stretch2, N = np.linalg.eigh(F.T @ F)
    inverse = N @ np.diag(stretch2**-0.5) @ N.T
    K0 = np.linalg.det(F) * inverse @ k @ inverse
    systems = []
    for conductivity, finite in ((k, True), (K0, False)):
        fd.ModelingSpace("3D")
        mesh = fd.mesh.box_mesh(nx=2, ny=2, nz=2, elm_type="hex8")
        material = fd.constitutivelaw.ThermalProperties(conductivity, 2, 1)
        heat = fd.weakform.HeatEquation(material, nlgeom=nlgeom if finite else False)
        heat.storage.assembly_options["mat_lumping"] = False
        assembly = fd.Assembly.create(heat, mesh)
        if finite:
            assembly.sv["F"] = np.repeat(F[:, :, None], assembly.n_gauss_points, axis=2)
        pb = fd.problem.NonLinear(assembly)
        pb.set_solver("direct_scipy")
        pb.set_dof("Temp", 300)
        pb.set_time_integrator(fd.time.FIRST_ORDER, fd.time.BackwardEuler())
        pb.initialize()
        pb.dtime = 0.2
        pb.set_start()
        pb._dU = 4 + 3 * mesh.nodes[:, 0]
        pb.update()
        systems.append(
            (assembly.current.get_global_matrix().toarray(), pb.get_D().copy())
        )
    for transformed, reference in zip(*systems):
        np.testing.assert_allclose(transformed, reference, atol=1e-9, rtol=1e-9)


def test_reference_conductivity_is_objective():
    """A superposed rotation leaves the reference conduction operator unchanged
    and rotates the spatial heat flux."""
    U = np.array([[1.3, 0.1, 0], [0.1, 0.9, 0.05], [0, 0.05, 1.1]])
    angle = np.pi / 2
    Q = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ]
    )
    results = []
    for F in (U, Q @ U):
        fd.ModelingSpace("3D")
        mesh = fd.mesh.box_mesh(nx=2, ny=2, nz=2, elm_type="hex8")
        material = fd.constitutivelaw.ThermalProperties(np.diag([1.2, 0.8, 0.6]), 2, 1)
        assembly = fd.Assembly.create(
            fd.weakform.HeatEquation(material, nlgeom="TL"), mesh
        )
        assembly.sv["F"] = np.repeat(F[:, :, None], assembly.n_gauss_points, axis=2)
        pb = fd.problem.NonLinear(assembly)
        pb.set_solver("direct_scipy")
        pb.set_dof("Temp", 300)
        pb.set_time_integrator(fd.time.FIRST_ORDER, fd.time.BackwardEuler())
        pb.initialize()
        pb.dtime = 0.2
        pb.set_start()
        pb._dU = 4 + 3 * mesh.nodes[:, 0] - 2 * mesh.nodes[:, 1]
        pb.update()
        results.append(
            (
                assembly.current.get_global_matrix().toarray(),
                pb.get_D().copy(),
                np.asarray(assembly.sv["HeatFlux"]),
            )
        )
    (matrix, residual, flux), (rotated_matrix, rotated_residual, rotated_flux) = results
    np.testing.assert_allclose(rotated_matrix, matrix, atol=1e-10)
    np.testing.assert_allclose(rotated_residual, residual, atol=1e-10)
    np.testing.assert_allclose(rotated_flux, Q @ flux, atol=1e-10)


@pytest.mark.parametrize("formulation", ["TL", "UL"])
@pytest.mark.parametrize("reference_temperature", [None, 280.0])
def test_eliso_stress_is_the_hencky_stress(formulation, reference_temperature):
    """tau = 2 mu ln V + lambda tr(ln V) 1 - 3 K alpha (T - T_ref) 1, sigma = tau/J."""
    rho, c_p, E, nu, alpha = LAWS["ELISO"][0]
    pb, assembly, _ = _model(
        formulation, "ELISO", reference_temperature=reference_temperature
    )
    pb.initialize()
    pb.dtime = 0.2
    pb.set_start()
    pb._dU = _trial(pb)
    pb.update()
    F = np.asarray(assembly.sv["F"]).transpose(2, 0, 1)
    values, vectors = np.linalg.eigh(F @ F.transpose(0, 2, 1))
    log_v = np.einsum("nik,nk,njk->nij", vectors, 0.5 * np.log(values), vectors)
    lame, shear = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    reference = 300 if reference_temperature is None else reference_temperature
    theta = np.asarray(assembly.sv["Temp"]) - reference
    pressure = (
        lame * np.trace(log_v, axis1=1, axis2=2) - E / (1 - 2 * nu) * alpha * theta
    )
    kirchhoff = 2 * shear * log_v + pressure[:, None, None] * np.eye(3)
    expected = kirchhoff / np.linalg.det(F)[:, None, None]
    np.testing.assert_allclose(
        assembly.sv["Stress"].to_tensor().transpose(2, 0, 1),
        expected,
        rtol=1e-9,
        atol=1e-9,
    )


def test_zero_initial_temperature_is_a_model_error_in_finite_strain():
    pb, _, _ = _model()
    pb.set_dof("Temp", 0)
    with pytest.raises(ValueError, match="initial Temp"):
        pb.initialize()


@pytest.mark.parametrize("formulation", ["TL", "UL"])
def test_uncoupled_heat_equation_keeps_its_form_next_to_finite_strain(formulation):
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(nx=3, ny=2, elm_type="quad4")
    mechanical = fd.weakform.StressEquilibrium(
        fd.constitutivelaw.ElasticIsotrop(100, 0.2), nlgeom=formulation
    )
    # Point-wise conductivity: only the undeformed form accepts it.
    k = 1.0 + np.zeros(mesh.n_elements * 4)
    conductivity = [[k, 0, 0], [0, k, 0], [0, 0, k]]
    heat = fd.weakform.HeatEquation(
        fd.constitutivelaw.ThermalProperties(conductivity, 2, 1)
    )
    assembly = fd.Assembly.create(mechanical + heat, mesh)
    pb = fd.problem.NonLinear(assembly)
    pb.set_solver("direct_scipy")
    pb.set_time_integrator(fd.time.FIRST_ORDER, fd.time.BackwardEuler())
    pb.set_dof("Temp", 300)
    left, right = mesh.find_nodes("X", 0), mesh.find_nodes("X", 1)
    pb.bc.add("Dirichlet", left, "Disp", 0)
    pb.bc.add("Dirichlet", right, "DispX", 0.05)
    with pytest.warns(UserWarning, match="without thermo-mechanical coupling"):
        pb.nlsolve(dt=0.5, tmax=1, update_dt=False, print_info=0)
    leaves = list(assembly.iter_leaf())
    assert all("ReferenceHeatFlux" not in leaf.sv for leaf in leaves)
    np.testing.assert_allclose(pb.get_temp(), 300)


def _uncoupled(formulation, lumped, conductivity=1.0):
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(nx=4, ny=3, elm_type="quad4")
    mechanical = fd.weakform.StressEquilibrium(
        fd.constitutivelaw.ElasticIsotrop(100, 0.2), nlgeom=formulation
    )
    heat = fd.weakform.HeatEquation(
        fd.constitutivelaw.ThermalProperties(conductivity, 2, 3),
        lumped_capacity=lumped,
    )
    assembly = fd.Assembly.create(mechanical + heat, mesh)
    pb = fd.problem.NonLinear(assembly)
    pb.set_solver("direct_scipy")
    pb.set_time_integrator(fd.time.FIRST_ORDER, fd.time.BackwardEuler())
    pb.set_dof("Temp", 300)
    x = mesh.nodes[:, 0]
    nodes = np.arange(mesh.n_nodes)
    pb.bc.add("Dirichlet", nodes, "DispX", 0.4 * x**2)  # nonuniform volume change
    pb.bc.add("Dirichlet", nodes, "DispY", 0)
    pb.bc.add("Dirichlet", nodes[x == 0], "Temp", 300, start_value=300)
    pb.bc.add("Dirichlet", nodes[x == 1], "Temp", 340, start_value=300)
    pb.set_nr_criterion("Displacement", tol=1e-10, max_subiter=4)
    return pb, mesh


@pytest.mark.filterwarnings("ignore:HeatEquation and StressEquilibrium")
@pytest.mark.parametrize("lumped", [True, False])
def test_uncoupled_heat_equation_is_the_same_next_to_tl_and_ul(lumped):
    """Transient conduction, anisotropic, in a body whose volume changes."""
    temperatures = []
    for formulation in ("TL", "UL"):
        pb, _ = _uncoupled(
            formulation, lumped, [[1.2, 0.15, 0], [0.15, 0.8, 0], [0, 0, 1]]
        )
        pb.nlsolve(dt=0.05, tmax=0.2, update_dt=False, print_info=0)
        temperatures.append(pb.get_temp().copy())
    assert np.ptp(temperatures[0]) > 30
    np.testing.assert_allclose(temperatures[1], temperatures[0], rtol=1e-10)


@pytest.mark.filterwarnings("ignore:HeatEquation and StressEquilibrium")
@pytest.mark.parametrize("formulation", ["TL", "UL"])
def test_uncoupled_steady_conduction_through_a_stretched_bar(formulation):
    """Linear in the reference coordinate, within the 4 allowed iterations."""
    pb, mesh = _uncoupled(formulation, True)
    pb.nlsolve(dt=1e8, tmax=1e8, update_dt=False, print_info=0)
    np.testing.assert_allclose(pb.get_temp(), 300 + 40 * mesh.nodes[:, 0], atol=1e-6)


def test_default_force_criterion_checks_each_field():
    """A heat flow much larger than the forces must not hide the mechanics."""
    pb, assembly, _ = _model("UL")
    mesh = pb.mesh
    left, right = (
        mesh.find_nodes("X", mesh.bounding_box.xmin),
        mesh.find_nodes("X", mesh.bounding_box.xmax),
    )
    pb.bc.add("Dirichlet", left, "Disp", 0)
    pb.bc.add("Dirichlet", left, "Temp", 300)
    pb.bc.add("Neumann", right, "DispX", 1e-3)
    # 1e5 times the force, and a temperature rise the law still accepts
    pb.bc.add("Neumann", right, "Temp", 1e2)
    assert pb.nr_parameters["criterion"] == "Force"
    pb.nlsolve(dt=0.5, tmax=1, update_dt=False, print_info=0)
    assert set(pb.nr_errors) == {"Disp", "Temp"}
    tol = pb.nr_parameters["tol"]
    assert max(pb.nr_errors.values()) < tol
    # the single norm over both fields is far below the mechanical error
    residual = pb._get_free_dof_residual()
    force = np.linalg.norm(pb.get_ext_forces(include_mpc=False))
    assert np.linalg.norm(residual) / force < pb.nr_errors["Disp"]


@pytest.mark.parametrize("formulation", ["TL", "UL"])
def test_default_force_criterion_converges_on_a_self_equilibrated_field(formulation):
    # free expansion: displacement reactions and residual are both round-off
    alpha = np.array([0.008, 0.010, 0.012])
    pb, assembly, material = _model(
        formulation, "ELORT", props=_with_expansion("ELORT", list(alpha))
    )
    for axis in "XYZ":
        pb.bc.add("Dirichlet", pb.mesh.find_nodes(axis, 0), "Disp" + axis, 0)
    pb.bc.add("Dirichlet", np.arange(pb.mesh.n_nodes), "Temp", 320, start_value=300)
    pb.nlsolve(dt=0.1, tmax=0.2, update_dt=False, print_info=0)
    expected = np.expm1(alpha * 20)[:, None] * pb.mesh.nodes.T
    np.testing.assert_allclose(pb.get_disp(), expected, atol=1e-6)
