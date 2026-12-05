"""Coupled block derivatives, energy balance, history and solver regressions."""

import numpy as np
import pytest

import fedoo as fd
from fedoo.core.assembly import Assembly


# thermal props of umat_T, [rho, c_p, ...], and the number of state variables
LAWS = {
    "ELISO": ([1, 2, 100, 0.2, 0.001], 1),
    # axis, EL, ET, nuTL, nuTT, GLT, alphaL, alphaT
    "ELIST": ([1, 2, 1, 150, 100, 0.2, 0.25, 35, 0.001, 0.002], 1),
    # Ex, Ey, Ez, nuxy, nuxz, nuyz, Gxy, Gxz, Gyz, alphax, alphay, alphaz
    "ELORT": (
        [1, 2, 150, 100, 90, 0.2, 0.15, 0.25, 40, 35, 30, 0.001, 0.002, 0.003],
        1,
    ),
}


def _law(umat="ELISO", reference_temperature=300, conductivity=1):
    props, n_statev = LAWS[umat]
    return fd.constitutivelaw.SimcoonThermoMechanical(
        umat,
        props,
        conductivity,
        n_statev=n_statev,
        reference_temperature=reference_temperature,
    )


def _model(material=None, heat_first=False, dynamic=False):
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(nx=3, ny=2, elm_type="quad4")
    if material is None:
        material = _law()
    mechanical = fd.weakform.StressEquilibrium(material)
    thermal = fd.weakform.HeatEquation(material)
    wf = thermal + mechanical if heat_first else mechanical + thermal
    assembly = fd.Assembly.create(wf, mesh)
    pb = fd.problem.NonLinear(assembly)
    pb.set_solver("direct_scipy")
    pb.set_time_integrator(fd.time.FIRST_ORDER, fd.time.BackwardEuler())
    if dynamic:
        pb.set_time_integrator(fd.time.SECOND_ORDER, fd.time.Newmark())
    pb.set_dof("Temp", 300.0)
    return pb, assembly, material


@pytest.mark.parametrize("heat_first", [False, True])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("umat", ["ELISO", "ELIST", "ELORT"])
def test_all_coupled_blocks_match_residual_derivatives(heat_first, dynamic, umat):
    pb, assembly, _ = _model(_law(umat), heat_first=heat_first, dynamic=dynamic)
    assert isinstance(assembly, Assembly)  # one material history, not an AssemblySum
    pb.initialize()
    pb.dtime = 0.1
    pb.set_start()
    rng = np.random.default_rng(12)
    trial = rng.normal(size=pb.n_dof) * 0.001
    pb._dU = trial.copy()
    pb.update()
    tangent = assembly.get_global_matrix().copy()
    assert not assembly.assume_sym
    rank = assembly.space.variable_rank("Temp")
    thermal = np.arange(rank * pb.mesh.n_nodes, (rank + 1) * pb.mesh.n_nodes)
    mechanical = np.setdiff1d(np.arange(pb.n_dof), thermal)
    assert np.linalg.norm(tangent[mechanical][:, thermal].toarray()) > 0
    assert np.linalg.norm(tangent[thermal][:, mechanical].toarray()) > 0
    for indices in (mechanical, thermal):
        direction = np.zeros(pb.n_dof)
        direction[indices] = rng.normal(size=len(indices))
        h = 1e-5
        pb._dU = trial + h * direction
        pb.update(compute="vector")
        plus = -pb.get_D().copy()
        pb._dU = trial - h * direction
        pb.update(compute="vector")
        minus = -pb.get_D().copy()
        np.testing.assert_allclose(
            (plus - minus) / (2 * h), tangent @ direction, rtol=1e-6, atol=1e-6
        )


def _field_criterion(pb):
    pb.set_nr_criterion(
        "Fields",
        fields={
            "Disp": {"atol": 1e-9, "rtol": 1e-9},
            "Temp": {"atol": 1e-9, "rtol": 1e-9},
        },
    )


def test_adiabatic_thermoelastic_heating_and_rollback():
    pb, assembly, material = _model()
    # Uniform plane-strain extension with adiabatic thermal boundaries.
    nodes = np.arange(pb.mesh.n_nodes)
    pb.bc.add("Dirichlet", nodes, "DispX", 0.01 * pb.mesh.nodes[:, 0])
    pb.bc.add("Dirichlet", nodes, "DispY", 0.0)
    _field_criterion(pb)
    pb.nlsolve(dt=0.05, tmax=0.1, update_dt=False, print_info=0)
    # umat_T keeps the entropy rho c_p ln(T/T0) + alpha tr(sigma) of each
    # step: rho c_p ln(T/T_start) + 3 K alpha (d_eps - 3 alpha dT) = 0.
    rho, c_p, E, nu, alpha = LAWS["ELISO"][0]
    bulk = E / (3 * (1 - 2 * nu))
    expected = 300.0
    for _ in range(2):
        start = expected
        for _ in range(50):  # scalar Newton
            residual = rho * c_p * np.log(expected / start) + 3 * bulk * alpha * (
                0.005 - 3 * alpha * (expected - start)
            )
            expected -= residual / (rho * c_p / expected - 9 * bulk * alpha**2)
    assert expected < 300
    np.testing.assert_allclose(pb.get_temp(), expected, atol=1e-9)
    saved = pb.get_temp().copy()
    pb._dU = np.ones(pb.n_dof) * 0.1
    pb.update()
    pb.dtime = 0.025  # retry with a new time step
    pb.to_start()
    np.testing.assert_array_equal(pb.get_temp(), saved)
    np.testing.assert_allclose(assembly.sv["HeatSource"], 0, atol=1e-12)
    assert max(pb.nr_errors.values()) < 1


def test_uniform_heat_input_does_not_double_count_capacity():
    capacity = 2.0
    material = fd.constitutivelaw.SimcoonThermoMechanical(
        "ELISO", [1, capacity, 100, 0.2, 0], 1, reference_temperature=300
    )
    pb, assembly, _ = _model(material)
    pb.bc.add("Dirichlet", np.arange(pb.mesh.n_nodes), "Disp", 0)
    # Unit square, constant integrated heat input: Q*dt = C*delta_T.
    # Small delta_T also tests Simcoon's continuum thermal tangent accurately.
    pb.bc.add(
        "Neumann",
        np.arange(pb.mesh.n_nodes),
        "Temp",
        0.001 / pb.mesh.n_nodes,
        time_func=lambda t: 1,
    )
    _field_criterion(pb)
    pb.nlsolve(dt=0.1, tmax=0.1, update_dt=False, print_info=0)
    # Nodal equal loading is not uniform on this mesh. Compare integrated energy.
    temperature_gp = assembly.convert_data(pb.get_temp(), "Node", "GaussPoint")
    mean_temperature = float(np.mean(temperature_gp))  # equal-size elements/weights
    np.testing.assert_allclose(
        mean_temperature, 300 + 0.001 * 0.1 / capacity, atol=1e-9
    )


def test_prescribed_temperature_mechanics_and_separate_thermal_problem():
    material = _law()
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(nx=3, ny=2, elm_type="quad4")
    assembly = fd.Assembly.create(fd.weakform.StressEquilibrium(material), mesh)
    assembly.sv["Temp"] = 310.0  # externally supplied thermal history
    pb = fd.problem.NonLinear(assembly)
    pb.set_solver("direct_scipy")
    pb.bc.add("Dirichlet", np.arange(mesh.n_nodes), "Disp", 0)
    pb.nlsolve(dt=0.1, tmax=0.1, print_info=0)
    beta = 100 * 0.001 / (1 - 2 * 0.2)
    stress = assembly.sv["Stress"].asarray()
    np.testing.assert_allclose(stress[:3], -10 * beta, rtol=1e-10)
    np.testing.assert_allclose(stress[3:], 0, atol=1e-12)

    fd.ModelingSpace("2Dplane")
    material = _law()
    thermal = fd.Assembly.create(fd.weakform.HeatEquation(material), mesh)
    heat = fd.problem.NonLinear(thermal)
    heat.set_solver("direct_scipy")
    heat.set_dof("Temp", 300)
    heat.set_time_integrator(fd.time.FIRST_ORDER, fd.time.BackwardEuler())
    heat.bc.add("Dirichlet", np.arange(mesh.n_nodes), "Temp", 310, start_value=300)
    heat.nlsolve(dt=0.1, tmax=0.1, print_info=0)
    np.testing.assert_allclose(heat.get_temp(), 310)


def test_incompatible_quadrature_is_rejected():
    pb, assembly, material = _model()
    mechanical = fd.weakform.StressEquilibrium(material)
    thermal = fd.weakform.HeatEquation(material)
    thermal.assembly_options["n_elm_gp"] = 1
    with pytest.raises(ValueError, match="matching quadrature"):
        fd.Assembly.create(mechanical + thermal, pb.mesh)


def test_field_criterion_does_not_hide_a_thermal_residual_and_handles_mpc():
    pb, _, _ = _model()
    pb.bc.add(fd.MPC([[1], [0]], ["Temp", "Temp"], [1, -1]))
    pb.apply_boundary_conditions()
    pb.set_D(np.zeros(pb.n_dof))
    _field_criterion(pb)
    assert pb.compute_nr_error() == 0
    residual = np.zeros(pb.n_dof)
    pb._set_vect_component(residual, "Temp", 1e-6)
    pb.set_D(residual)
    assert pb.compute_nr_error() > 1
    pb.set_nr_criterion("Fields", fields={"Disp": {"atol": 1e-9}})
    with pytest.raises(ValueError, match="cover every free DOF"):
        pb.compute_nr_error()


def test_shared_material_is_evaluated_once_per_trial(monkeypatch):
    pb, _, material = _model()
    pb.initialize()
    count = []
    original = material.update

    def evaluate(*args, **kwargs):
        count.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(material, "update", evaluate)
    pb.dtime = 0.1
    pb.update()
    assert len(count) == 1


@pytest.mark.parametrize(
    "kernel, n_statev, extra", [("EPICP", 8, []), ("EPKCP", 14, [10])]
)
def test_simcoon_plastic_trials_do_not_modify_committed_history(
    kernel, n_statev, extra
):
    material = fd.constitutivelaw.SimcoonThermoMechanical(
        kernel,
        [1, 10, 1000, 0.3, 0.001, 1, 10, 1] + extra,
        1,
        n_statev=n_statev,
        reference_temperature=300,
    )
    pb, assembly, _ = _model(material)
    pb.initialize()
    pb.dtime = 0.1
    pb.set_start()
    committed = assembly.sv_start["Statev"].copy()
    pb._dU = np.zeros(pb.n_dof)
    pb._dU[: pb.mesh.n_nodes] = 0.02 * pb.mesh.nodes[:, 0]
    pb.update()
    plastic = assembly.sv["Statev"].copy()
    assert np.max(plastic[1]) > 0
    np.testing.assert_array_equal(assembly.sv_start["Statev"], committed)
    pb.update()
    np.testing.assert_allclose(assembly.sv["Statev"], plastic)
    pb._dU *= 0.01
    pb.update()
    np.testing.assert_allclose(assembly.sv["Statev"][1], 0, atol=1e-12)
    pb.dtime = 0.05
    pb.to_start()
    np.testing.assert_array_equal(assembly.sv["Statev"], committed)


def test_simcoon_temperature_initialization_at_time_zero_is_preserved():
    material = fd.constitutivelaw.SimcoonThermoMechanical(
        "ELISO",
        [1, 2, 100, 0.2, 0.001],
        1,
        reference_temperature=300,
    )
    pb, assembly, _ = _model(material)
    nodes = np.arange(pb.mesh.n_nodes)
    pb.bc.add("Dirichlet", nodes, "Disp", 0)
    pb.bc.add("Dirichlet", nodes, "Temp", 305, start_value=300)
    pb.nlsolve(dt=0.1, tmax=0.1, update_dt=False, print_info=0)
    np.testing.assert_allclose(assembly.sv["Statev"][0], 300)
    np.testing.assert_allclose(assembly.sv["Stress"].asarray()[:3], -5 / 6, atol=1e-12)


def test_guarded_modes_and_invalid_field_tolerances():
    pb, _, material = _model()
    for fields in ({"Temp": {"atol": -1}}, {"Temp": {"rtol": None}}, {"Temp": {}}):
        with pytest.raises(ValueError):
            pb.set_nr_criterion("Fields", fields=fields)
    pb.set_time_integrator(fd.time.SECOND_ORDER, fd.time.GeneralizedAlpha(alpha_f=0.1))
    with pytest.raises(NotImplementedError, match="endpoint Newmark"):
        pb.initialize()
    with pytest.raises(ValueError, match="same material instance"):
        other = fd.constitutivelaw.ThermalProperties(1, 2, 1)
        fd.Assembly.create(
            fd.weakform.StressEquilibrium(material) + fd.weakform.HeatEquation(other),
            pb.mesh,
        )


def test_fields_with_blocked_temperature_work_with_infinity_norm():
    pb, _, _ = _model()
    pb.bc.add("Dirichlet", np.arange(pb.mesh.n_nodes), "Temp", 300)
    pb.apply_boundary_conditions()
    pb.set_D(np.zeros(pb.n_dof))
    _field_criterion(pb)
    pb.nr_parameters["norm_type"] = np.inf
    assert pb.compute_nr_error() == 0


@pytest.mark.parametrize("umat", ["ELISO", "ELIST", "ELORT"])
def test_three_dimensional_stress_free_thermal_expansion(umat):
    """Principal expansion coefficients of the law along the global axes."""
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=2, ny=2, nz=2, elm_type="hex8")
    material = _law(umat)
    assembly = fd.Assembly.create(
        fd.weakform.StressEquilibrium(material) + fd.weakform.HeatEquation(material),
        mesh,
    )
    pb = fd.problem.NonLinear(assembly)
    pb.set_solver("direct_scipy")
    pb.set_dof("Temp", 300)
    pb.set_time_integrator(fd.time.FIRST_ORDER, fd.time.BackwardEuler())
    _field_criterion(pb)
    for axis in "XYZ":
        pb.bc.add("Dirichlet", mesh.find_nodes(axis, 0), "Disp" + axis, 0)
    pb.bc.add("Dirichlet", np.arange(mesh.n_nodes), "Temp", 310, start_value=300)
    pb.nlsolve(dt=0.1, tmax=0.1, print_info=0)
    alpha = {
        "ELISO": [0.001, 0.001, 0.001],
        "ELIST": [0.001, 0.002, 0.002],  # axis 1 is the longitudinal one
        "ELORT": [0.001, 0.002, 0.003],
    }[umat]
    expected = np.asarray(alpha)[:, None] * 10 * mesh.nodes.T
    np.testing.assert_allclose(pb.get_disp(), expected, atol=1e-10)
    np.testing.assert_allclose(assembly.sv["Stress"].asarray(), 0, atol=1e-10)


def test_fields_reject_mpc_that_mixes_thermal_and_mechanical_units():
    pb, _, _ = _model()
    pb.bc.add(fd.MPC([[1], [0]], ["Temp", "DispX"], [1, -1]))
    pb.apply_boundary_conditions()
    pb.set_D(np.zeros(pb.n_dof))
    _field_criterion(pb)
    with pytest.raises(ValueError, match="mixing different fields"):
        pb.compute_nr_error()


def _periodic_cell():
    """Coupled periodic cell stretched by its mean strain."""
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=3, ny=3, nz=3, elm_type="hex8")
    material = fd.constitutivelaw.SimcoonThermoMechanical(
        "ELISO", [1, 2, 100, 0.2, 1e-3], 1.0, reference_temperature=300
    )
    wf = fd.weakform.StressEquilibrium(material) + fd.weakform.HeatEquation(material)
    pb = fd.problem.NonLinear(fd.Assembly.create(wf, mesh))
    pb.set_solver("direct_scipy")
    pb.set_time_integrator(fd.time.FIRST_ORDER, fd.time.BackwardEuler())
    pb.bc.add(fd.constraint.PeriodicBC("small_strain"))
    pb.bc.add("Dirichlet", mesh.nearest_node(mesh.bounding_box.center), "Disp", 0)
    pb.bc.add("Dirichlet", "E_xx", 0.01)
    for name in ("E_xy", "E_xz", "E_yz"):
        pb.bc.add("Dirichlet", name, 0)
    pb.set_dof("Temp", 300)  # after the global unknowns of the cell exist
    return pb


def test_fields_group_the_unknowns_tied_by_periodic_conditions():
    pb = _periodic_cell()
    pb.set_nr_criterion(
        "Fields", fields={"Disp": {"rtol": 1e-8}, "Temp": {"atol": 1e-9}}
    )
    pb.apply_boundary_conditions()
    pb.set_D(np.zeros(pb.n_dof))
    with pytest.raises(ValueError, match="cover every free DOF"):
        pb.compute_nr_error()

    pb = _periodic_cell()
    fields = {("Disp", "MeanStrain"): {"rtol": 1e-8}, "Temp": {"atol": 1e-9}}
    pb.set_nr_criterion("Fields", fields=fields)
    pb.nlsolve(dt=1.0, tmax=1.0, update_dt=False, print_info=0)
    assert set(pb.nr_errors) == set(fields)
    # adiabatic stretch with free lateral strains: uniform cooling (Kelvin)
    stress = 100 * 0.01
    np.testing.assert_allclose(pb.get_temp() - 300, -300 * 1e-3 * stress / 2, rtol=2e-2)

    with pytest.raises(ValueError, match="doesn't exist"):
        pb.set_nr_criterion("Fields", fields={("Disp", "Nothing"): {"rtol": 1e-8}})


def test_default_force_criterion_checks_the_temperature_of_a_periodic_cell():
    pb = _periodic_cell()
    pb.apply_boundary_conditions()
    pb.set_D(np.zeros(pb.n_dof))
    errors = pb._force_errors_by_field()
    assert "Temp" in errors and len(errors) == 2
    residual = np.zeros(pb.n_dof)
    pb._set_vect_component(residual, "Temp", 1.0)
    pb.set_D(residual)
    assert pb._force_errors_by_field()["Temp"] > 1


def test_default_force_criterion_keeps_one_norm_only_when_fields_do_not_split():
    """An MPC mixing the fields uses the single norm; other errors surface."""
    pb, _, _ = _model()
    pb.bc.add(fd.MPC([[1], [0]], ["Temp", "DispX"], [1, -1]))
    pb.apply_boundary_conditions()
    pb.set_D(np.zeros(pb.n_dof))
    assert pb._force_errors_by_field() is None
    assert np.isfinite(pb.compute_nr_error())

    pb, _, _ = _model()
    pb.apply_boundary_conditions()
    pb.set_D(np.zeros(pb.n_dof))
    assert set(pb._force_errors_by_field()) == {"Disp", "Temp"}

    def unrelated_failure(factor=None):
        raise ValueError("unrelated")

    pb._flux_roundoff = unrelated_failure
    with pytest.raises(ValueError, match="unrelated"):
        pb.compute_nr_error()


def test_coupled_material_split_over_two_assemblies_is_refused():
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(nx=3, ny=2, elm_type="quad4")
    material = _law()
    # The heat assembly would read a frozen strain: no thermoelastic source.
    assembly = fd.Assembly.create(
        fd.weakform.StressEquilibrium(material), mesh
    ) + fd.Assembly.create(fd.weakform.HeatEquation(material), mesh)
    pb = fd.problem.NonLinear(assembly)
    pb.set_time_integrator(fd.time.FIRST_ORDER, fd.time.BackwardEuler())
    pb.set_dof("Temp", 300.0)
    with pytest.raises(ValueError, match="separate assemblies"):
        pb.initialize()


def test_coupled_material_shared_by_mechanical_assemblies_is_accepted():
    # mechanics only, at the reference temperature: nothing is split
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(nx=3, ny=2, elm_type="quad4")
    material = _law()
    assembly = fd.Assembly.create(
        fd.weakform.StressEquilibrium(material), mesh
    ) + fd.Assembly.create(fd.weakform.StressEquilibrium(material), mesh)
    fd.problem.NonLinear(assembly).initialize()


@pytest.mark.parametrize("separate", [False, True])
def test_heat_and_mechanics_with_different_materials_warn_and_run(separate):
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(nx=3, ny=2, elm_type="quad4")
    mechanical = fd.weakform.StressEquilibrium(
        fd.constitutivelaw.ElasticIsotrop(100, 0.2)
    )
    heat = fd.weakform.HeatEquation(fd.constitutivelaw.ThermalProperties(1, 2, 1))
    if separate:
        assembly = fd.Assembly.create(mechanical, mesh) + fd.Assembly.create(heat, mesh)
    else:
        assembly = fd.Assembly.create(mechanical + heat, mesh)
    pb = fd.problem.NonLinear(assembly)
    pb.set_solver("direct_scipy")
    pb.set_time_integrator(fd.time.FIRST_ORDER, fd.time.BackwardEuler())
    pb.set_dof("Temp", 300.0)
    left, right = mesh.find_nodes("X", 0), mesh.find_nodes("X", 1)
    pb.bc.add("Dirichlet", left, "Disp", 0)
    pb.bc.add("Dirichlet", right, "DispX", 0.01)
    with pytest.warns(UserWarning, match="without thermo-mechanical coupling"):
        pb.nlsolve(dt=0.1, tmax=0.1, update_dt=False, print_info=0)
    np.testing.assert_allclose(pb.get_temp(), 300.0)


@pytest.mark.parametrize("temperature", [{"atol": 1e-9}, {"rtol": 1e-8}])
def test_field_reference_excludes_the_residual_of_unloaded_dofs(temperature):
    pb, _, _ = _model()
    left, right = pb.mesh.find_nodes("X", 0), pb.mesh.find_nodes("X", 1)
    pb.bc.add("Dirichlet", left, "Disp", 0)
    pb.bc.add("Dirichlet", right, "DispX", 0.01)
    # Disp is scaled by its reactions. Adiabatic Temp has no reaction and no
    # load: its reference is zero, not its own residual.
    pb.set_nr_criterion("Fields", fields={"Disp": {"rtol": 1e-8}, "Temp": temperature})
    if "atol" in temperature:
        pb.nlsolve(dt=0.05, tmax=0.1, update_dt=False, print_info=0)
        assert pb.nr_errors["Temp"] < 1 and pb.get_temp().max() < 300
    else:
        with pytest.raises(ValueError, match="give it an atol"):
            pb.nlsolve(dt=0.05, tmax=0.1, update_dt=False, print_info=0)


def test_nonpositive_temperature_is_a_model_error_then_a_recoverable_state():
    from fedoo.core.base import InvalidKinematicStateError

    pb, assembly, material = _model()
    pb.set_dof("Temp", 0.0)  # forgotten initial temperature
    with pytest.raises(ValueError, match="initial Temp"):
        pb.initialize()

    pb, assembly, material = _model()
    pb.initialize()
    pb.dtime = 0.1
    pb.set_start()
    overshoot = pb._new_vect_dof()
    pb._set_vect_component(overshoot, "Temp", -400.0)
    pb._dU = overshoot  # Newton iterate below absolute zero
    with pytest.raises(InvalidKinematicStateError):
        material.update(assembly, pb)


def test_coupled_material_has_a_single_density():
    material = fd.constitutivelaw.SimcoonThermoMechanical(
        "ELISO", [3, 2, 100, 0.2, 0.001], 1
    )
    with pytest.raises(ValueError, match="density"):
        material.set_density(5)
    assert material.set_density(3).density == 3


@pytest.mark.parametrize("umat", ["ELISO", "ZENER"])
def test_reference_temperature_stresses_a_clamped_body(umat):
    """Initial field at 350 K, stress-free at 293.15 K: sigma = -beta (T - T_ref)."""
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=2, ny=2, nz=2, elm_type="hex8")
    viscous = [50, 0.2, 40.0, 20.0] if umat == "ZENER" else []
    material = fd.constitutivelaw.SimcoonThermoMechanical(
        umat,
        [1, 2, 100, 0.2, 0.001] + viscous,
        1,
        n_statev=8,
        reference_temperature=293.15,
    )
    assembly = fd.Assembly.create(
        fd.weakform.StressEquilibrium(material) + fd.weakform.HeatEquation(material),
        mesh,
    )
    pb = fd.problem.NonLinear(assembly)
    pb.set_solver("direct_scipy")
    pb.set_dof("Temp", 350)
    pb.set_time_integrator(fd.time.FIRST_ORDER, fd.time.BackwardEuler())
    _field_criterion(pb)
    nodes = np.arange(mesh.n_nodes)
    pb.bc.add("Dirichlet", nodes, "Disp", 0)
    pb.bc.add("Dirichlet", nodes, "Temp", 350, start_value=350)
    beta = 100 * 0.001 / (1 - 2 * 0.2)
    pb.initialize()  # the initial state is already the stressed one
    initial = np.asarray(assembly.sv["Stress"].asarray())
    np.testing.assert_allclose(initial[:3], -beta * (350 - 293.15), rtol=1e-10)
    np.testing.assert_allclose(assembly.sv["HeatSource"], 0, atol=1e-12)
    pb.nlsolve(dt=0.1, tmax=0.1, print_info=0)
    if umat == "ZENER":  # the stress relaxes: only the initial value is known
        assert np.all(np.isfinite(assembly.sv["Stress"].asarray()))
        return
    stress = np.asarray(assembly.sv["Stress"].asarray())
    np.testing.assert_allclose(stress[:3], -beta * (350 - 293.15), rtol=1e-10)
    np.testing.assert_allclose(stress[3:], 0, atol=1e-10)


def test_simcoon_rate_dependent_law_is_integrated_once_per_increment():
    sim = pytest.importorskip("simcoon")
    props = [1, 2, 100, 0.2, 0.001, 50, 0.2, 40.0, 20.0]
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=2, ny=2, nz=2, elm_type="hex8")
    material = fd.constitutivelaw.SimcoonThermoMechanical(
        "ZENER", props, 1.0, n_statev=8
    )
    assembly = fd.Assembly.create(
        fd.weakform.StressEquilibrium(material) + fd.weakform.HeatEquation(material),
        mesh,
    )
    pb = fd.problem.NonLinear(assembly)
    pb.set_solver("direct_scipy")
    pb.set_dof("Temp", 300)
    pb.set_time_integrator(fd.time.FIRST_ORDER, fd.time.BackwardEuler())
    nodes = np.arange(mesh.n_nodes)
    pb.bc.add("Dirichlet", nodes, "DispX", 0.01 * mesh.nodes[:, 0])
    pb.bc.add("Dirichlet", nodes, ["DispY", "DispZ"], 0)
    pb.bc.add("Dirichlet", nodes, "Temp", 300, start_value=300)
    dt, n_step = 0.5, 4
    pb.nlsolve(dt=dt, tmax=dt * n_step, update_dt=False, print_info=0)

    # same strain history on one material point
    strain, stress = np.zeros((6, 1), order="F"), np.zeros((6, 1), order="F")
    statev, wm, wt = (np.zeros((n, 1), order="F") for n in (8, 4, 3))
    rotation = np.eye(3)[:, :, None].copy(order="F")
    props = np.asfortranarray(np.array(props, dtype=float)[:, None])
    temperature, increment = np.full(1, 300.0), np.zeros((6, 1), order="F")

    def step(increment, time, dtime, start):
        out = sim.umat_T(
            "ZENER", strain, increment, stress, rotation, props, statev, time,
            dtime, wm, wt, temperature, np.zeros(1), ndi=3, n_threads=1, start=start,
        )  # fmt: skip
        return [np.asfortranarray(value) for value in out[:4]]

    stress, statev, wm, wt = step(increment, 0.0, 0.0, True)
    increment[0] = 0.01 / n_step
    for i in range(n_step):
        stress, statev, wm, wt = step(increment, i * dt, dt, False)
        strain = np.asfortranarray(strain + increment)
    result = assembly.sv["Stress"].asarray()
    np.testing.assert_allclose(result, np.tile(stress, result.shape[1]), atol=1e-10)


def _clamped_block(set_temperature=True, conductivity=1.0):
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=2, ny=2, nz=2, elm_type="hex8")
    material = fd.constitutivelaw.SimcoonThermoMechanical(
        "ELISO", [1.0, 2.0, 100.0, 0.2, 1e-3], conductivity
    )
    wf = fd.weakform.StressEquilibrium(material) + fd.weakform.HeatEquation(material)
    assembly = fd.Assembly.create(wf, mesh)
    pb = fd.problem.NonLinear(assembly)
    pb.set_solver("direct_scipy")
    pb.set_time_integrator(fd.time.FIRST_ORDER, fd.time.BackwardEuler())
    if set_temperature:
        pb.set_dof("Temp", 300)
    return pb, assembly, mesh


def test_forgotten_initial_temperature_is_refused():
    """Without set_dof the nodes would start from 0 K and the law from 293.15 K."""
    pb, _, mesh = _clamped_block(set_temperature=False)
    pb.bc.add("Dirichlet", np.arange(mesh.n_nodes), "Disp", 0)
    pb.bc.add("Dirichlet", np.arange(mesh.n_nodes), "Temp", 310)
    with pytest.raises(ValueError, match="initial Temp field"):
        pb.nlsolve(dt=1.0, tmax=1.0, update_dt=False, print_info=0)


def test_converged_heat_source_is_kept_for_the_outputs():
    """HeatSource is reset for the next prediction; the converged one stays."""
    pb, assembly, mesh = _clamped_block(conductivity=0.0)
    for axis in "XYZ":
        pb.bc.add("Dirichlet", mesh.find_nodes(axis, 0), "Disp" + axis, 0)
    pb.bc.add("Dirichlet", mesh.find_nodes("X", 1), "DispX", 0.05)
    _field_criterion(pb)  # the adiabatic field has no reaction: absolute tolerance
    pb.nlsolve(dt=0.25, tmax=1.0, update_dt=False, print_info=0)
    assert np.mean(assembly.sv["Temp"]) < 299.5  # stretching cools the block
    np.testing.assert_allclose(assembly.sv["HeatSource"], 0, atol=1e-12)
    # adiabatic: the local heat balance, capacity included, vanishes at convergence
    converged = np.asarray(assembly.sv["HeatSourceConverged"])
    assert converged.shape == (assembly.n_gauss_points,)
    np.testing.assert_allclose(converged, 0, atol=1e-8)


@pytest.mark.parametrize("elm_type", ["tri3", "tri6"])
@pytest.mark.parametrize("nlgeom", [False, "UL"])
def test_coupled_problem_on_triangles_shares_the_standard_quadrature(elm_type, nlgeom):
    """Mechanics and heat share the standard rule and one assembly."""
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(nx=4, ny=4, elm_type=elm_type)
    material = fd.constitutivelaw.SimcoonThermoMechanical(
        "ELISO", [1.0, 2.0, 100.0, 0.2, 1e-3], 1.0, reference_temperature=300
    )
    wf = fd.weakform.StressEquilibrium(material, nlgeom=nlgeom)
    wf = wf + fd.weakform.HeatEquation(material)
    assembly = fd.Assembly.create(wf, mesh)
    pb = fd.problem.NonLinear(assembly)
    pb.set_solver("direct_scipy")
    pb.set_time_integrator(fd.time.FIRST_ORDER, fd.time.BackwardEuler())
    pb.set_dof("Temp", 300)
    left, right = mesh.find_nodes("X", 0), mesh.find_nodes("X", 1)
    pb.bc.add("Dirichlet", left, "Disp", 0)
    pb.bc.add("Dirichlet", left, "Temp", 300, start_value=300)
    pb.bc.add("Dirichlet", right, "Temp", 320, start_value=300)
    _field_criterion(pb)
    pb.nlsolve(dt=0.25, tmax=1.0, update_dt=False, print_info=0)
    assert assembly.n_elm_gp == {"tri3": 3, "tri6": 7}[elm_type]
    assert 305 < pb.get_temp().mean() < 312
    assert pb.get_disp("DispX").max() > 0.005


def test_converged_heat_source_survives_a_commit_without_increment():
    """Starting another nlsolve must not replace it by the source of a null step."""
    pb, assembly, mesh = _clamped_block()
    pb.bc.add("Dirichlet", np.arange(mesh.n_nodes), "Disp", 0)
    pb.bc.add("Dirichlet", mesh.find_nodes("X", 0), "Temp", 300, start_value=300)
    pb.bc.add("Dirichlet", mesh.find_nodes("X", 1), "Temp", 320, start_value=300)
    _field_criterion(pb)
    pb.nlsolve(dt=0.25, tmax=1.0, update_dt=False, print_info=0)
    converged = np.array(assembly.sv["HeatSourceConverged"])
    assert np.abs(converged).max() > 1  # heat is being stored
    pb.set_start()  # what a second nlsolve does first
    np.testing.assert_array_equal(assembly.sv["HeatSourceConverged"], converged)
    pb.nlsolve(dt=0.25, t0=1.0, tmax=1.5, update_dt=False, print_info=0)
    assert not np.array_equal(assembly.sv["HeatSourceConverged"], converged)


@pytest.mark.parametrize("coupled", [True, False])
def test_heat_flux_is_available_in_small_strain(coupled, tmp_path):
    """Steady conduction through a bar: q = -k dT / L, also as an output."""
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(nx=5, ny=3, x_max=2.0, y_max=1.0, elm_type="quad4")
    if coupled:
        material = fd.constitutivelaw.SimcoonThermoMechanical(
            "ELISO", [1.0, 2.0, 100.0, 0.2, 0.0], 3.0
        )
        wf = fd.weakform.StressEquilibrium(material) + fd.weakform.HeatEquation(
            material
        )
    else:
        wf = fd.weakform.HeatEquation(fd.constitutivelaw.ThermalProperties(3.0, 2, 1))
    assembly = fd.Assembly.create(wf, mesh)
    pb = fd.problem.NonLinear(assembly)
    pb.set_solver("direct_scipy")
    pb.set_time_integrator(fd.time.FIRST_ORDER, fd.time.BackwardEuler())
    pb.set_dof("Temp", 300)
    if coupled:
        pb.bc.add("Dirichlet", np.arange(mesh.n_nodes), "Disp", 0)
    pb.bc.add("Dirichlet", mesh.find_nodes("X", 0), "Temp", 300, start_value=300)
    pb.bc.add("Dirichlet", mesh.find_nodes("X", 2), "Temp", 340, start_value=300)
    pb.add_output(str(tmp_path / "flux"), assembly, ["Temp", "HeatFlux"])
    pb.nlsolve(dt=1e8, tmax=1e8, update_dt=False, print_info=0)
    flux = np.asarray(assembly.sv["HeatFlux"])
    assert flux.shape == (3, assembly.n_gauss_points)
    np.testing.assert_allclose(flux[0], -3.0 * 40 / 2.0, rtol=1e-6)
    np.testing.assert_allclose(flux[1:], 0, atol=1e-6)


def test_fields_criterion_reaches_the_roundoff_floor():
    """An absolute tolerance below the round-off of the fluxes still converges.

    The floor of the heat residual grows with the conductivity and with the
    absolute temperature: 1e-14 is unreachable here without the floor.
    """
    pb, assembly, mesh = _clamped_block(conductivity=1e6)
    pb.bc.add("Dirichlet", mesh.find_nodes("X", 0), "Disp", 0)
    pb.bc.add("Dirichlet", mesh.find_nodes("X", 0), "Temp", 300)
    pb.bc.add("Dirichlet", mesh.find_nodes("X", 1), "Temp", 310)
    pb.set_nr_criterion(
        "Fields",
        fields={
            "Disp": {"atol": 1e-14, "rtol": 1e-12},
            "Temp": {"atol": 1e-14, "rtol": 1e-12},
        },
    )
    pb.nlsolve(dt=0.5, tmax=1.0, update_dt=False, print_info=0)
    np.testing.assert_allclose(pb.get_temp()[mesh.find_nodes("X", 0.5)], 305, atol=1e-6)
