"""Limit on the change of a variable over one time increment (max_increment)."""

import numpy as np
import pytest

import fedoo as fd


def _heat_bar(nx=20, time_func=None):
    """Bar at 300 K whose left end is heated to 400 K over the analysis."""
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(nx=nx + 1, ny=2, x_max=1.0, y_max=0.05)
    material = fd.constitutivelaw.ThermalProperties(1.0, 1.0, 1.0)
    heat = fd.weakform.HeatEquation(material)
    # consistent capacity: the tangent is then exact at any time step
    heat.storage.assembly_options["mat_lumping"] = False
    assembly = fd.Assembly.create(heat, mesh)
    pb = fd.problem.NonLinear(assembly)
    pb.set_solver("direct_scipy")
    pb.set_time_integrator(fd.time.FIRST_ORDER, fd.time.BackwardEuler())
    pb.set_nr_criterion("Displacement", tol=1e-10, max_subiter=20)
    pb.set_dof("Temp", 300.0)
    hot = mesh.find_nodes("X", 0.0)
    pb.bc.add("Dirichlet", hot, "Temp", 400.0, time_func=time_func)
    free = np.setdiff1d(np.arange(mesh.n_nodes), hot)
    return pb, free


def _history(pb):
    """Temperatures and times recorded after each accepted increment."""
    times, fields = [], []

    def record(problem):
        times.append(problem.time)
        fields.append(problem.get_temp().copy())

    return times, fields, record


def _solve(pb, **kwargs):
    times, fields, record = _history(pb)
    times.append(0.0)
    fields.append(np.full(pb.mesh.n_nodes, 300.0))
    options = dict(dt=0.5, tmax=0.5, dt_min=1e-9, print_info=0, callback=record)
    options.update(kwargs)
    pb.nlsolve(exec_callback_at_each_iter=True, **options)
    return np.array(times), np.array(fields)


def test_without_limit_one_increment_is_taken():
    pb, free = _heat_bar()
    times, fields = _solve(pb)
    np.testing.assert_allclose(np.diff(times), [0.5])
    assert np.abs(fields[-1] - fields[0])[free].max() > 60


def test_every_accepted_increment_respects_the_limit():
    pb, free = _heat_bar()
    times, fields = _solve(pb, max_increment={"Temp": 10.0})
    assert times[-1] == pytest.approx(0.5, rel=1e-7)
    changes = np.abs(np.diff(fields, axis=0))[:, free].max(axis=1)
    assert changes.max() <= 10.0
    assert len(times) > 8
    # the step is not cut more than needed: most increments use the allowance
    assert np.median(changes) > 4.0


def test_prescribed_nodes_are_not_counted():
    """A Dirichlet jump of 100 K does not break a limit of 60 K."""
    pb, free = _heat_bar(time_func=lambda t: 1.0 if t > 0 else 0.0)
    times, fields = _solve(pb, dt=1e-3, tmax=1e-3, max_increment={"Temp": 60.0})
    np.testing.assert_allclose(np.diff(times), [1e-3])
    change = np.abs(fields[-1] - fields[0])
    assert change.max() == pytest.approx(100.0)
    assert 1.0 < change[free].max() < 60.0


def test_rejected_attempts_leave_no_trace():
    """Replaying the accepted steps without any rejection gives the same state."""
    pb, _ = _heat_bar()
    times, fields = _solve(pb, max_increment={"Temp": 10.0})
    replay, _ = _heat_bar()
    replay.tmax = 0.5
    replay.init_bc_start_value()
    replay.initialize()
    for start, end in zip(times[:-1], times[1:]):
        # the stepping of nlsolve, one accepted increment at a time
        replay._dtime_prev = replay.dtime
        replay.dtime = end - start
        replay.set_start()
        converged, _, _ = replay.solve_time_increment()
        assert converged
        replay.time = end
    np.testing.assert_allclose(replay.get_temp(), fields[-1], rtol=0, atol=1e-9)


def test_fixed_time_step_raises_when_the_limit_is_exceeded():
    pb, _ = _heat_bar()
    with pytest.raises(RuntimeError, match="max_increment limit"):
        _solve(pb, update_dt=False, max_increment={"Temp": 10.0})
    # the rejected increment is rolled back
    np.testing.assert_allclose(pb.get_temp()[pb.mesh.find_nodes("X", 1.0)], 300.0)


def test_unreachable_limit_stops_at_dt_min():
    pb, _ = _heat_bar()
    with pytest.raises(RuntimeError, match="dt_min.*cannot be met"):
        _solve(pb, dt_min=1e-2, max_increment={"Temp": 1e-3})


def test_a_limit_never_reached_changes_nothing():
    reference, _ = _heat_bar()
    times_ref, fields_ref = _solve(reference, dt=0.01)
    pb, _ = _heat_bar()
    times, fields = _solve(pb, dt=0.01, max_increment={"Temp": 1e6})
    np.testing.assert_array_equal(times, times_ref)
    np.testing.assert_array_equal(fields, fields_ref)


def test_invalid_limits_are_refused():
    pb, _ = _heat_bar()
    with pytest.raises(ValueError, match="unknown variable"):
        pb.nlsolve(max_increment={"Pressure": 1.0}, print_info=0)
    with pytest.raises(ValueError, match="strictly positive"):
        pb.nlsolve(max_increment={"Temp": 0.0}, print_info=0)


@pytest.mark.parametrize("name", ["DispX", "Disp"])
def test_displacement_component_or_vector(name):
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(nx=11, ny=3, x_max=1.0, y_max=0.2)
    material = fd.constitutivelaw.ElasticIsotrop(100.0, 0.3)
    assembly = fd.Assembly.create(fd.weakform.StressEquilibrium(material), mesh)
    pb = fd.problem.NonLinear(assembly)
    pb.set_solver("direct_scipy")
    left, right = mesh.find_nodes("X", 0.0), mesh.find_nodes("X", 1.0)
    pb.bc.add("Dirichlet", left, "Disp", 0)
    pb.bc.add("Dirichlet", right, "DispX", 0.1)
    free = np.setdiff1d(np.arange(mesh.n_nodes), np.r_[left, right])
    times, fields = [0.0], [np.zeros(mesh.n_nodes)]

    def record(problem):
        times.append(problem.time)
        fields.append(problem.get_disp("DispX").copy())

    pb.nlsolve(
        dt=1.0,
        tmax=1.0,
        print_info=0,
        max_increment={name: 0.01},
        callback=record,
        exec_callback_at_each_iter=True,
    )
    assert times[-1] == pytest.approx(1.0, rel=1e-7)
    changes = np.abs(np.diff(np.array(fields), axis=0))[:, free].max(axis=1)
    assert changes.max() <= 0.01
    np.testing.assert_allclose(pb.get_disp("DispX")[right], 0.1)


def test_limit_with_a_multi_point_constraint():
    """Tied nodes are checked like the others; only Dirichlet nodes are skipped."""
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(nx=11, ny=3, x_max=1.0, y_max=0.2)
    material = fd.constitutivelaw.ElasticIsotrop(100.0, 0.3)
    assembly = fd.Assembly.create(fd.weakform.StressEquilibrium(material), mesh)
    pb = fd.problem.NonLinear(assembly)
    pb.set_solver("direct_scipy")
    left, right = mesh.find_nodes("X", 0.0), mesh.find_nodes("X", 1.0)
    middle = mesh.find_nodes("X", 0.5)
    pb.bc.add("Dirichlet", left, "Disp", 0)
    pb.bc.add("Dirichlet", right, "DispX", 0.1)
    # the mid section stays plane: same DispX on its nodes
    slaves, masters = middle[1:], np.full(len(middle) - 1, middle[0])
    pb.bc.mpc(
        [slaves, masters],
        ["DispX", "DispX"],
        [np.ones(len(slaves)), -np.ones(len(slaves))],
        constant=None,
    )
    steps = []
    pb.nlsolve(
        dt=1.0,
        tmax=1.0,
        print_info=0,
        max_increment={"DispX": 0.01},
        callback=lambda problem: steps.append(problem.get_disp("DispX")[middle].copy()),
        exec_callback_at_each_iter=True,
    )
    steps = np.array(steps)
    assert pb.time == pytest.approx(1.0, rel=1e-7)
    assert np.abs(np.diff(steps, axis=0)).max() <= 0.01
    np.testing.assert_allclose(steps[-1], steps[-1][0], atol=1e-12)
    assert len(steps) > 5
