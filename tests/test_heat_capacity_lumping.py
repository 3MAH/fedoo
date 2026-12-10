"""The lumped heat capacity acts on nodal values in the matrix and the residual.

With a lumped matrix and a Gauss-point (consistent) residual the tangent was
not the derivative of the residual. Both are now lumped by default, and both
consistent with ``mat_lumping=False``.
"""

import numpy as np
import pytest

import fedoo as fd

RHO, CAPACITY, CONDUCTIVITY = 2.0, 3.0, 1.5


def _bar(elm_type="quad4", n=10, lumped=True, length=1.0):
    """Insulated bar of n elements along X, initial temperature 300."""
    fd.Assembly.delete_memory()
    if elm_type.startswith(("hex", "tet")):
        fd.ModelingSpace("3D")
        mesh = fd.mesh.box_mesh(
            nx=n + 1,
            ny=2,
            nz=2,
            x_max=length,
            y_max=length / n,
            z_max=length / n,
            elm_type=elm_type,
        )
    else:
        fd.ModelingSpace("2Dplane")
        mesh = fd.mesh.rectangle_mesh(
            nx=n + 1, ny=2, x_max=length, y_max=length / n, elm_type=elm_type
        )
    material = fd.constitutivelaw.ThermalProperties(CONDUCTIVITY, CAPACITY, RHO)
    wf = fd.weakform.HeatEquation(material)
    wf.storage.assembly_options["mat_lumping"] = lumped
    assembly = fd.Assembly.create(wf, mesh)
    pb = fd.problem.NonLinear(assembly)
    pb.set_solver("direct_scipy")
    pb.set_time_integrator(fd.time.FIRST_ORDER, fd.time.BackwardEuler())
    pb.set_dof("Temp", 300.0)
    return pb, assembly, mesh


def _tangent_error(pb, assembly, dt):
    """Relative gap between the assembled matrix and a central FD of -D."""
    pb.initialize()
    pb.dtime = dt
    pb.set_start()
    rng = np.random.default_rng(3)
    trial = 5.0 * rng.normal(size=pb.n_dof)
    pb._dU = trial.copy()
    pb.update()
    matrix = assembly.current.get_global_matrix().toarray()
    direction, step = rng.normal(size=pb.n_dof), 1e-3
    residual = []
    for sign in (1, -1):
        pb._dU = trial + sign * step * direction
        pb.update(compute="vector")
        residual.append(-pb.get_D().copy())
    expected = (residual[0] - residual[1]) / (2 * step)
    actual = matrix @ direction
    return np.abs(actual - expected).max() / np.abs(expected).max()


@pytest.mark.parametrize("lumped", [True, False])
@pytest.mark.parametrize("elm_type", ["quad4", "tri3", "hex8", "quad8"])
@pytest.mark.parametrize("dt", [1e-3, 1.0])
def test_matrix_is_the_derivative_of_the_residual(elm_type, lumped, dt):
    pb, assembly, _ = _bar(elm_type, n=4, lumped=lumped)
    assert _tangent_error(pb, assembly, dt) < 1e-9


def _shock(elm_type, lumped, fourier, n=10, n_steps=10):
    """Lowest temperature seen after a 300 -> 400 K step on the end X = 0."""
    pb, _, mesh = _bar(elm_type, n=n, lumped=lumped)
    dt = fourier * RHO * CAPACITY * (1.0 / n) ** 2 / CONDUCTIVITY
    pb.bc.add(
        "Dirichlet",
        mesh.find_nodes("X", 0.0),
        "Temp",
        400.0,
        time_func=lambda t: 1.0 if t > 0 else 0.0,
    )
    pb.set_nr_criterion("Force", tol=1e-9, max_subiter=3)
    lowest, iterations = [], []

    def record(problem):
        lowest.append(problem.get_temp().min())

    pb.nlsolve(
        dt=dt,
        tmax=n_steps * dt,
        update_dt=False,
        print_info=0,
        callback=record,
        exec_callback_at_each_iter=True,
    )
    return min(lowest)


@pytest.mark.parametrize("elm_type", ["quad4", "hex8"])
@pytest.mark.parametrize("fourier", [0.001, 0.01, 0.1, 1.0])
def test_lumped_capacity_has_no_undershoot_under_a_thermal_shock(elm_type, fourier):
    """A lumped capacity keeps the discrete maximum principle at any step."""
    assert _shock(elm_type, True, fourier) > 300.0 - 1e-9


@pytest.mark.parametrize("elm_type", ["quad4", "hex8"])
def test_consistent_capacity_undershoots_below_the_fourier_bound(elm_type):
    """Consistent capacity: undershoot when dt < rho c h^2 / (6 k)."""
    assert _shock(elm_type, False, 0.01) < 300.0 - 10.0
    assert _shock(elm_type, False, 1.0) > 300.0 - 1e-9


@pytest.mark.parametrize("lumped", [True, False])
def test_a_linear_transient_step_converges_in_one_iteration(lumped):
    pb, _, mesh = _bar("quad4", lumped=lumped)
    pb.bc.add("Dirichlet", mesh.find_nodes("X", 0.0), "Temp", 400.0)
    pb.set_nr_criterion("Force", tol=1e-9, max_subiter=3)
    pb.initialize()
    pb.tmax, pb.dtime = 1e-3, 1e-3
    pb.set_start()
    pb.time = 0.0
    converged, n_iter, error = pb.solve_time_increment()
    assert converged, f"not converged, error {error:g}"
    assert n_iter <= 1


def test_insulated_bar_conserves_the_lumped_heat():
    """sum(d_i T_i) is constant, d being the lumped capacity of each node."""
    pb, assembly, mesh = _bar("quad4", lumped=True)
    x = mesh.nodes[:, 0]
    pb.set_dof("Temp", np.where(x < 0.5, 250.0, 350.0))
    capacity = fd.weakform.HeatCapacity(
        fd.constitutivelaw.ThermalProperties(CONDUCTIVITY, CAPACITY, RHO)
    )
    pb.initialize()
    weights = assembly.lumped_operator_apply(
        capacity.get_weak_equation(assembly, pb), np.ones(pb.n_dof)
    )
    assert weights.sum() == pytest.approx(RHO * CAPACITY * 1.0 * 0.1)
    start = weights @ pb.get_temp()
    # no reaction nor load scales the Force criterion of an insulated body
    pb.set_nr_criterion("Displacement", tol=1e-10, max_subiter=3)
    pb.nlsolve(dt=0.05, tmax=1.0, update_dt=False, print_info=0)
    assert np.ptp(pb.get_temp()) < 40.0  # the two halves have exchanged heat
    assert weights @ pb.get_temp() == pytest.approx(start, rel=1e-12)


@pytest.mark.parametrize("elm_type", ["quad8", "tri6", "hex20"])
def test_elements_with_nonpositive_row_sums_fall_back_to_a_consistent_capacity(
    elm_type,
):
    """Serendipity corners have negative row sums: a lumped capacity is unstable."""
    pb, assembly, _ = _bar(elm_type, n=4, lumped=True)
    with pytest.warns(UserWarning, match="Row-sum lumping"):
        error = _tangent_error(pb, assembly, 1e-3)
    assert error < 1e-9
    # same matrix as the explicitly consistent capacity
    lumped = assembly.current.get_global_matrix().toarray()
    pb, assembly, _ = _bar(elm_type, n=4, lumped=False)
    assert _tangent_error(pb, assembly, 1e-3) < 1e-9
    np.testing.assert_allclose(
        lumped, assembly.current.get_global_matrix().toarray(), rtol=1e-12, atol=1e-12
    )
