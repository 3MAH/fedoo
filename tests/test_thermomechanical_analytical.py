"""Thermo-mechanical coupling against closed-form solutions."""

import numpy as np
import pytest

import fedoo as fd

E, NU, RHO, CAPACITY = 100.0, 0.2, 1.0, 2.0


def _material(alpha=0.0, conductivity=1.0):
    # props[1] is the capacity per mass at constant stress
    return fd.constitutivelaw.SimcoonThermoMechanical(
        "ELISO", [RHO, CAPACITY, E, NU, alpha], conductivity, reference_temperature=300
    )


def _problem(material, mesh, nlgeom=False, transient=True):
    heat = fd.weakform.HeatEquation(material, nlgeom="TL" if nlgeom else None)
    wf = fd.weakform.StressEquilibrium(material, nlgeom=nlgeom) + heat
    assembly = fd.Assembly.create(wf, mesh)
    pb = fd.problem.NonLinear(assembly)
    pb.set_solver("direct_scipy")
    if transient:
        pb.set_time_integrator(fd.time.FIRST_ORDER, fd.time.BackwardEuler())
    return pb, assembly


def _tight(pb):
    pb.set_nr_criterion(
        "Fields",
        fields={
            "Disp": {"atol": 1e-12, "rtol": 1e-10},
            "Temp": {"atol": 1e-12, "rtol": 1e-10},
        },
    )


def _conduction_error(dt, n_elements=80):
    """Decay of a sine temperature profile between two ends kept at 300 K."""
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(
        nx=n_elements + 1, ny=2, x_max=1.0, y_max=1.0 / n_elements, elm_type="quad4"
    )
    pb, _ = _problem(_material(), mesh)
    amplitude, t_end = 10.0, 0.05
    x = mesh.nodes[:, 0]
    pb.set_dof("Temp", 300 + amplitude * np.sin(np.pi * x))
    pb.bc.add("Dirichlet", np.arange(mesh.n_nodes), "Disp", 0)
    ends = np.r_[mesh.find_nodes("X", 0.0), mesh.find_nodes("X", 1.0)]
    pb.bc.add("Dirichlet", ends, "Temp", 300, start_value=300)
    _tight(pb)
    pb.nlsolve(dt=dt, tmax=t_end, update_dt=False, print_info=0)
    diffusivity = 1.0 / (RHO * CAPACITY)
    exact = 300 + amplitude * np.sin(np.pi * x) * np.exp(
        -diffusivity * np.pi**2 * t_end
    )
    return np.abs(pb.get_temp() - exact).max() / amplitude


def test_transient_conduction_converges_at_first_order():
    coarse = _conduction_error(0.005)
    fine = _conduction_error(0.0025)
    assert fine < 2e-3
    assert 1.8 < coarse / fine < 2.2  # backward Euler


def test_adiabatic_cooling_under_uniaxial_stress():
    """Kelvin's formula dT = -T alpha dsigma / (rho c_sigma), to first order."""
    alpha, stress, temperature = 1e-3, 0.01, 300.0
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=2, ny=2, nz=2, elm_type="hex8")
    pb, _ = _problem(_material(alpha), mesh)
    pb.set_dof("Temp", temperature)
    for axis in "XYZ":
        pb.bc.add("Dirichlet", mesh.find_nodes(axis, 0), "Disp" + axis, 0)
    face = mesh.find_nodes("X", 1.0)
    pb.bc.add("Neumann", face, "DispX", stress / len(face))
    _tight(pb)
    pb.nlsolve(dt=1.0, tmax=1.0, update_dt=False, print_info=0)
    expected = -temperature * alpha * stress / (RHO * CAPACITY)
    np.testing.assert_allclose(pb.get_temp() - temperature, expected, rtol=1e-3)


@pytest.mark.parametrize("nlgeom", ["TL", "UL"])
def test_steady_conduction_through_a_stretched_bar(nlgeom):
    """Isotropic conduction is linear in the current coordinate."""
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(nx=11, ny=2, x_max=1.0, y_max=0.1, elm_type="quad4")
    pb, assembly = _problem(_material(), mesh, nlgeom)  # no expansion
    pb.set_dof("Temp", 300)
    x = mesh.nodes[:, 0]
    nodes = np.arange(mesh.n_nodes)
    pb.bc.add("Dirichlet", nodes, "DispX", 0.4 * x**2)  # stretch 1 + 0.8 x
    pb.bc.add("Dirichlet", nodes, "DispY", 0)
    pb.bc.add("Dirichlet", mesh.find_nodes("X", 0.0), "Temp", 300, start_value=300)
    pb.bc.add("Dirichlet", mesh.find_nodes("X", 1.0), "Temp", 340, start_value=300)
    _tight(pb)
    # one long step: the capacity term is negligible
    pb.nlsolve(dt=1e8, tmax=1e8, update_dt=False, print_info=0)
    current = x + 0.4 * x**2
    np.testing.assert_allclose(pb.get_temp(), 300 + 40 * current / 1.4, atol=1e-5)
    flux = np.asarray(assembly.sv["HeatFlux"])
    np.testing.assert_allclose(flux[0], -40 / 1.4, rtol=1e-6)
    np.testing.assert_allclose(flux[1], 0, atol=1e-6)


def _energy_defect(nlgeom, dt, alpha, t_end=0.4, conductivity=1.0):
    """Largest gap between stored energy and load work, per unit of work.

    Insulated bar pulled by a ramped end load: the kinetic and internal
    energies sum to the work. With the entropy of umat_T,
    eta = rho c_p ln(T/T0) + alpha tr(sigma), the internal energy is
    e = W(eps_e) + T alpha tr(sigma) + rho c_p (T - T0), eps_e = eps - alpha (T - T0).
    """
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(nx=11, ny=2, x_max=1.0, y_max=0.1, elm_type="quad4")
    pb, assembly = _problem(_material(alpha, conductivity), mesh, nlgeom)
    pb.set_time_integrator(fd.time.SECOND_ORDER, fd.time.Newmark())
    mass = fd.Assembly.create(fd.weakform.Inertia(RHO), mesh).get_global_matrix()
    pb.set_dof("Temp", 300)
    pb.bc.add("Dirichlet", mesh.find_nodes("X", 0.0), "DispX", 0)
    pb.bc.add("Dirichlet", mesh.find_nodes("Y", 0.0), "DispY", 0)
    loaded, load = mesh.find_nodes("X", 1.0), 2.0
    pb.bc.add("Neumann", loaded, "DispX", load / len(loaded))
    _tight(pb)
    lame, shear = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))
    stress_per_kelvin = alpha * E / (1 - 2 * NU)  # beta = 3 K alpha
    previous = {"disp": 0.0, "force": 0.0}
    work, stored = [0.0], []

    def record(problem):
        # the load of the converged step: t_fact already holds the next one
        force = load * problem.time / t_end
        disp = np.mean(problem.get_disp("DispX")[loaded])
        work.append(
            work[-1] + 0.5 * (force + previous["force"]) * (disp - previous["disp"])
        )
        previous.update(disp=disp, force=force)
        velocity = problem.get_results(assembly, ["Velocity"], "Node")
        velocity = np.asarray(velocity.node_data["Velocity"]).ravel()
        temperature = np.asarray(assembly.sv["Temp"])
        strain = np.array(assembly.sv["Strain"], dtype=float)
        strain[:3] -= alpha * (temperature - 300)  # elastic strain
        trace = strain[:3].sum(axis=0)
        internal = (
            0.5 * lame * trace**2
            + shear * ((strain[:3] ** 2).sum(axis=0) + 0.5 * (strain[3:] ** 2).sum(0))
            + temperature * stress_per_kelvin * trace
            + RHO * CAPACITY * (temperature - 300)
        )
        stored.append(
            0.5 * velocity @ (mass @ velocity) + assembly.integrate_field(internal)
        )

    pb.nlsolve(
        dt=dt,
        tmax=t_end,
        update_dt=False,
        print_info=0,
        callback=record,
        exec_callback_at_each_iter=True,
    )
    return np.abs(np.array(stored) - work[1:]).max() / work[-1]


def test_dynamic_energy_balance_without_expansion_is_exact():
    """Average-acceleration Newmark conserves energy next to an idle heat field."""
    assert _energy_defect(False, 0.01, alpha=0.0) < 1e-10


@pytest.mark.parametrize("nlgeom", [False, "TL", "UL"])
def test_dynamic_energy_balance_is_second_order_without_conduction(nlgeom):
    """Adiabatic limit: umat_T integrates the entropy of the step exactly.

    What remains is the trapezoidal work of Newmark on a stress that is not
    linear in the motion (thermoelastic heating, finite strain): order two.
    """
    coarse = _energy_defect(nlgeom, 0.01, alpha=2e-3, conductivity=1e-4)
    fine = _energy_defect(nlgeom, 0.005, alpha=2e-3, conductivity=1e-4)
    assert fine < 5e-5
    assert 3.7 < coarse / fine < 4.2


@pytest.mark.parametrize("nlgeom", [False, "TL", "UL"])
def test_dynamic_energy_balance_converges_with_conduction(nlgeom):
    """Conduction keeps the order two: the law stores exactly ``rho c_p dT``.

    Backward Euler conduction dissipates no energy, it only moves heat.
    """
    coarse = _energy_defect(nlgeom, 0.01, alpha=2e-3)
    fine = _energy_defect(nlgeom, 0.005, alpha=2e-3)
    assert fine < 5e-5
    assert 3.7 < coarse / fine < 4.2
