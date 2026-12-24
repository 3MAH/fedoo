"""An external displacement must satisfy the same constraints and equilibrium."""

import fedoo as fd
from fedoo.core.increment import FieldLoader, IncrementAssembly, displacement_data
import numpy as np
import pytest


def plate():
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(5, 5, elm_type="tri3")
    material = fd.constitutivelaw.ElasticIsotrop(1e3, 0.3)
    a = fd.Assembly.create(fd.weakform.StressEquilibrium(material), mesh, n_elm_gp=1)
    p = fd.problem.NonLinear(a)
    p.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0)
    p.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 0.01)
    p.set_solver("direct_scipy")
    p.set_nr_criterion("Force")
    return p


def run_stage(problem, solver=None, *, tmax=1.0, dt=0.5, update_dt=False, **options):
    problem.nlsolve(
        dt=dt,
        tmax=tmax,
        update_dt=update_dt,
        print_info=0,
        increment_solver=solver,
        **options,
    )


def solve(p, solver=None, adaptive=False, **options):
    run_stage(p, solver, update_dt=adaptive, tol_nr=1e-8, **options)
    return p.get_dof_solution().copy()


class Trial:
    def __init__(self, total):
        self.total = total
        self.commits = self.rejections = 0

    def __call__(self, problem, limit, tol):
        return problem.t_fact * self.total, 2

    def commit(self, problem):
        self.commits += 1

    def rollback(self, problem):
        self.rejections += 1


def test_rejected_then_accepted_trials_recover_fields_and_callbacks():
    ref = plate()
    expected = solve(ref)

    class RejectFirst(Trial):
        def __call__(self, problem, limit, tol):
            if not self.rejections:
                return None, limit
            return super().__call__(problem, limit, tol)

    trial = RejectFirst(expected)
    pb = plate()
    times = []
    actual = solve(
        pb,
        trial,
        True,
        callback=lambda p: times.append(p.time),
        exec_callback_at_each_iter=True,
    )
    assert trial.rejections == 1
    assert trial.commits == len(times) == pb.n_iter
    assert times[-1] == 1.0
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(
        pb.assembly.sv["Stress"], ref.assembly.sv["Stress"], atol=1e-12
    )
    np.testing.assert_allclose(pb.get_ext_forces(), ref.get_ext_forces(), atol=1e-12)


@pytest.mark.parametrize(
    "bad", ["zero", "shape", "nan", "complex", "count", "residual", "exception"]
)
def test_failed_trial_never_commits(bad):
    class Broken(Trial):
        def __call__(self, p, limit, tol):
            if bad == "exception":
                raise RuntimeError("failed trial")
            if bad == "count":
                return self.total, -1
            if bad == "residual":
                return p._Xbc.copy(), 1
            return {
                "zero": np.zeros_like(self.total),
                "shape": self.total[:, None],
                "nan": self.total * np.nan,
                "complex": self.total + 1j,
            }[bad], 1

    pb = plate()
    trial = Broken(solve(plate()))
    with pytest.raises(
        RuntimeError if bad in ("exception", "residual") else ValueError
    ):
        solve(pb, trial)
    assert (trial.commits, trial.rejections) == (0, 1)
    assert pb.time == 0
    assert not np.any(pb.get_dof_solution())
    assert not np.any(pb.assembly.sv["Stress"])


def test_increment_limit_rejects_equilibrated_displacement():
    trial = Trial(solve(plate()))
    pb = plate()
    with pytest.raises(RuntimeError, match="max_increment"):
        solve(pb, trial, max_increment={"Disp": 1e-5})
    assert (trial.commits, trial.rejections) == (0, 1)
    assert not np.any(pb.get_dof_solution())


def test_unsupported_criterion_does_not_change_default_solver():
    pb = plate()
    pb.set_nr_criterion("Displacement")
    with pytest.raises(ValueError, match="static Force"):
        solve(pb, lambda *_: pytest.fail("unexpected trial"))
    assert not pb._initialized
    np.testing.assert_allclose(solve(pb), solve(plate()), atol=1e-12)


def test_multipoint_constraint_is_checked_separately_from_dirichlet_values():
    def tied_plate():
        pb = plate()
        pb.bc.mpc([[8], [7]], ["DispY", "DispY"], [np.ones(1), -np.ones(1)])
        return pb

    x = solve(tied_plate())
    np.testing.assert_allclose(solve(tied_plate(), Trial(x)), x)
    with pytest.raises(ValueError, match="violates constraints"):
        solve(tied_plate(), Trial(solve(plate())))


def test_commit_error_restores_the_last_accepted_increment():
    class Stop(Trial):
        def commit(self, problem):
            if self.commits:
                raise RuntimeError("cancel trial")
            super().commit(problem)

    ref = plate()
    x = solve(ref)
    trial = Stop(x)
    pb = plate()
    with pytest.raises(RuntimeError, match="cancel trial"):
        solve(pb, trial)
    assert (trial.commits, trial.rejections) == (1, 1)
    assert pb.time == 0.5
    np.testing.assert_allclose(pb.get_dof_solution(), 0.5 * x)
    np.testing.assert_allclose(
        pb.assembly.sv["Stress"],
        0.5 * np.asarray(ref.assembly.sv["Stress"]),
        atol=1e-12,
    )


def test_external_assembly_cannot_commit_missing_forces():
    pb = plate()
    solver = IncrementAssembly(pb)
    solver.pending = True
    solver.global_vector = None
    with pytest.raises(RuntimeError, match="No checked trial"):
        solver.commit(pb)
    np.testing.assert_array_equal(solver.committed, np.zeros(pb.n_dof))


def test_external_assembly_acceptance_and_reset():
    reference = plate()
    solution = solve(reference)
    force = reference.get_ext_forces().copy()
    loads = []

    class Replay(IncrementAssembly):
        def solve_trial(self, pb, limit, tolerance):
            fixed, load, predictor = displacement_data(pb)
            np.testing.assert_allclose(load, 0)
            np.testing.assert_allclose(predictor[fixed], pb.t_fact * solution[fixed])
            self.force = pb.t_fact * force
            return pb.t_fact * solution, 1

        def internal_force(self):
            return self.force

        def accept(self, pb):
            factor = pb.t_fact

            def history():
                loads.append(factor)
                return np.array([factor])

            return {"History": FieldLoader(history)}

    pb = plate()
    source = pb.assembly
    solver = Replay(pb)
    pb.change_assembly(solver, update=False)
    with pytest.raises(RuntimeError):
        solver.commit(pb)
    np.testing.assert_allclose(solve(pb, solver), solution)
    assert not loads
    assert source.sv["History"] is source.sv["History"]
    assert loads == [1.0]
    np.testing.assert_allclose(pb.get_ext_forces(), force)
    with pytest.raises(RuntimeError):
        solver.commit(pb)
    pb.reset()
    assert pb.assembly is source and not source.sv


@pytest.mark.parametrize("bad", ["shape", "nan", "unbalanced"])
def test_external_assembly_discards_failed_forces(bad):
    solution = solve(plate())
    pb = plate()

    class BadForce(IncrementAssembly):
        def solve_trial(self, pb, limit, tolerance):
            return pb.t_fact * solution, 1

        def internal_force(self):
            if bad == "shape":
                return np.zeros((pb.n_dof, 1))
            return np.full(pb.n_dof, np.nan if bad == "nan" else 1.0)

        def accept(self, pb):
            pytest.fail("A failed trial cannot publish material history")

    solver = BadForce(pb)
    pb.change_assembly(solver, update=False)
    with pytest.raises((ValueError, RuntimeError)):
        solve(pb, solver)
    assert not solver.pending
    assert pb.time == 0
    np.testing.assert_array_equal(solver.global_vector, np.zeros(pb.n_dof))


def test_named_factory_runs_once_per_problem(monkeypatch):
    expected = solve(plate())
    trials = []

    def factory(problem, *, device):
        assert not problem._initialized
        assert device == "example"
        trial = Trial(expected)
        trials.append(trial)
        return trial

    def lookup(group, name):
        assert (group, name) == ("fedoo.increment_solvers", "custom")
        return factory

    monkeypatch.setattr("fedoo.problem.non_linear._load_solver", lookup)
    for _ in range(2):
        actual = solve(
            plate(), "Custom", increment_solver_options={"device": "example"}
        )
        np.testing.assert_allclose(actual, expected)
    assert [trial.commits for trial in trials] == [2, 2]


def test_named_factory_can_decline_before_initialization(monkeypatch):
    monkeypatch.setattr(
        "fedoo.problem.non_linear._load_solver", lambda *_: lambda problem: None
    )
    np.testing.assert_allclose(solve(plate(), "custom"), solve(plate()))


def test_bad_factory_or_options_fail_before_trial(monkeypatch):
    monkeypatch.setattr(
        "fedoo.problem.non_linear._load_solver", lambda *_: lambda problem: 0
    )
    pb = plate()
    with pytest.raises(TypeError, match="callable"):
        solve(pb, "custom")
    with pytest.raises(TypeError, match="named"):
        solve(pb, Trial(None), increment_solver_options={"device": "cpu"})
    assert not pb._initialized


def test_stress_model_reports_effective_kinematics_and_validates_frames(monkeypatch):
    from fedoo.core.increment import UnsupportedModelError, stress_equilibrium

    pb = plate()
    wf = pb.assembly.weakform
    law = wf.constitutivelaw
    monkeypatch.setattr(pb, "nlgeom", "TL", raising=False)
    monkeypatch.setattr(wf, "nlgeom", None)
    assert stress_equilibrium(pb) == (law, "TL")
    wf.nlgeom = False
    assert stress_equilibrium(pb) == (law, False)
    monkeypatch.setattr(law, "get_local_frame", lambda _: np.eye(3), raising=False)
    with pytest.raises(UnsupportedModelError, match="Rotated"):
        stress_equilibrium(pb)
    assert stress_equilibrium(pb, global_frame=False) == (law, False)


def test_quadrature_is_explicit_and_reference_follows_load_steps():
    from fedoo.core.increment import (
        UnsupportedModelError,
        force_reference,
        require_quadrature,
    )

    pb = plate()
    require_quadrature(pb.assembly, 1)
    with pytest.raises(UnsupportedModelError, match="3 Gauss points"):
        require_quadrature(pb.assembly)
    pb.assembly.n_elm_gp = 3
    require_quadrature(pb.assembly)
    with pytest.raises(UnsupportedModelError, match="Gauss point"):
        require_quadrature(pb.assembly, 1)
    reference = force_reference(pb)
    pb.nr_parameters["err0"] = 0.125
    assert reference(4.0) == 0.125
    pb.nr_parameters["err0"] = None
    assert reference(0.0) == 1.0
    assert reference(0.25) == 0.25


@pytest.mark.parametrize("stage", ["solver", "update"])
def test_invalid_kinematic_state_triggers_rollback_and_step_cut(stage):
    from fedoo.core.base import InvalidKinematicStateError

    expected = solve(plate())

    class CutOnce(Trial):
        def __init__(self, target):
            super().__init__(target)
            self.raised = False

        def __call__(self, problem, limit, tolerance):
            if stage == "solver" and not self.raised:
                self.raised = True
                raise InvalidKinematicStateError("inverted element")
            return super().__call__(problem, limit, tolerance)

    pb = plate()
    if stage == "update":
        orig_update = pb.assembly.update
        raised = {"done": False}

        def failing_update(problem, compute="all"):
            if not raised["done"] and compute == "vector":
                raised["done"] = True
                raise InvalidKinematicStateError("step cut requested")
            return orig_update(problem, compute=compute)

        pb.assembly.update = failing_update

    trial = CutOnce(expected)
    pb.set_nr_criterion("Force")
    run_stage(pb, trial, update_dt=True, tol_nr=1e-10)
    assert trial.rejections == 1
    assert trial.commits >= 2
    np.testing.assert_allclose(pb.get_dof_solution(), expected, atol=1e-12)


def test_unbalanced_fp32_forces_and_bad_err0_are_rejected():
    solution = solve(plate())

    class HugeFP32(IncrementAssembly):
        def solve_trial(self, pb, limit, tolerance):
            return pb.t_fact * solution, 1

        def internal_force(self):
            # Norm overflows in FP32 (1e20**2 > 3.4e38) while staying finite in FP64.
            return np.full(self.committed.shape, np.float32(1e20), dtype=np.float32)

        def accept(self, pb):
            pytest.fail("Severely unbalanced FP32 trial must not be accepted")

    pb = plate()
    solver = HugeFP32(pb)
    pb.change_assembly(solver, update=False)
    with pytest.raises(RuntimeError, match="not converged"):
        solve(pb, solver)

    for bad_err0 in (-1.0, 0.0, np.nan, np.inf):
        bad_pb = plate()
        bad_pb.set_nr_criterion("Force", err0=bad_err0)
        with pytest.raises(ValueError, match="err0"):
            bad_pb.check_increment_solver()


def test_tiny_fp64_forces_do_not_underflow_norm_to_zero():
    solution = solve(plate())

    class TinyFP64(IncrementAssembly):
        def solve_trial(self, pb, limit, tolerance):
            return pb.t_fact * solution, 1

        def internal_force(self):
            return np.full(self.committed.shape, 1e-200, dtype=np.float64)

        def accept(self, pb):
            pytest.fail("Unbalanced 1e-200 FP64 trial must not be accepted")

    pb = plate()
    solver = TinyFP64(pb)
    pb.change_assembly(solver, update=False)
    with pytest.raises(RuntimeError, match="not converged"):
        solve(pb, solver)
    # Check directly that compute_nr_error matches sqrt(n_free / n_dof) = sqrt(35/50).
    pb2 = plate()
    solver2 = TinyFP64(pb2)
    pb2.change_assembly(solver2, update=False)
    pb2.initialize()
    pb2.apply_boundary_conditions(0.5, 0.0)
    solver2.pending = True
    solver2.update(pb2, "vector")
    pb2._update_d()
    expected = np.sqrt(len(pb2._dof_free) / pb2.n_dof)
    np.testing.assert_allclose(pb2.compute_nr_error(), expected, rtol=1e-14)

    # Coupled displacement-temperature Force path must also avoid 1e-200 underflow.
    space = fd.ModelingSpace("2Dplane")
    space.new_variable("Temp")
    mesh = fd.mesh.rectangle_mesh(3, 3, elm_type="tri3")
    mat = fd.constitutivelaw.ElasticIsotrop(1e3, 0.3)
    asm = fd.Assembly.create(
        fd.weakform.StressEquilibrium(mat, space=space), mesh, n_elm_gp=1
    )
    pb_th = fd.problem.NonLinear(asm)
    pb_th.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
    pb_th.bc.add("Dirichlet", mesh.node_sets["left"], "Temp", 0.0)
    pb_th.set_nr_criterion("Force")
    pb_th.initialize()
    pb_th.apply_boundary_conditions(1.0, 0.0)
    pb_th.set_D(np.full(pb_th.n_dof, -1e-200, dtype=np.float64))
    err_th = pb_th.compute_nr_error()
    np.testing.assert_allclose(err_th, np.sqrt(2.0), rtol=1e-14)


def test_displacement_check_rejects_swapped_variables_and_mismatched_elm_type():
    from fedoo.core.increment import UnsupportedModelError, check_displacement_problem

    # Swapped variable registration: DispY gets rank 0 instead of DispX.
    space = fd.ModelingSpace("2Dplane")
    space.new_variable("DispY")
    space.new_variable("DispX")
    mesh = fd.mesh.rectangle_mesh(3, 3, elm_type="tri3")
    mat = fd.constitutivelaw.ElasticIsotrop(210000.0, 0.3)
    assembly = fd.Assembly.create(
        fd.weakform.StressEquilibrium(mat, space=space), mesh, n_elm_gp=1
    )
    pb = fd.problem.NonLinear(assembly)
    pb.set_nr_criterion("Force")
    with pytest.raises(UnsupportedModelError, match="standard DOF order"):
        check_displacement_problem(pb)

    # Mismatched element interpolation on a valid space.
    pb_ok = plate()
    pb_ok.assembly.elm_type = "tri6"
    with pytest.raises(UnsupportedModelError, match="element interpolation"):
        check_displacement_problem(pb_ok)


def test_commit_failure_restores_fields_without_materializing_lazy_loaders():
    reference = plate()
    solution = solve(reference)
    force = reference.get_ext_forces().copy()
    loaded = []

    class FailOnSecondAccept(IncrementAssembly):
        def __init__(self, pb):
            super().__init__(pb)
            self.calls = 0

        def solve_trial(self, pb, limit, tolerance):
            self.force = pb.t_fact * force
            return pb.t_fact * solution, 1

        def internal_force(self):
            return self.force

        def accept(self, pb):
            self.calls += 1
            if self.calls == 2:
                return "not-a-mapping"
            factor = pb.t_fact

            def load():
                loaded.append(factor)
                return np.array([factor])

            return {"History": FieldLoader(load)}

    pb = plate()
    source = pb.assembly
    solver = FailOnSecondAccept(pb)
    pb.change_assembly(solver, update=False)
    with pytest.raises(TypeError, match="mapping"):
        solve(pb, solver)
    IncrementAssembly(pb)  # Capturing initial state must leave lazy fields unloaded.
    assert not loaded
    assert pb.time == 0.5
    np.testing.assert_allclose(pb.get_dof_solution(), 0.5 * solution)
    np.testing.assert_allclose(pb.get_ext_forces(), 0.5 * force)
    np.testing.assert_array_equal(source.sv["History"], [0.5])
    assert loaded == [0.5]
    assert source.sv["History"] is source.sv["History"]
    assert loaded == [0.5]
    np.testing.assert_array_equal(source.sv_start["History"], [0.5])


def test_check_simcoon_material_enforces_integration_options():
    from fedoo.core.increment import UnsupportedModelError, check_simcoon_material

    props = np.array([210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0])
    good = fd.constitutivelaw.Simcoon("EPICP", props, tangent_mode=2)
    assert check_simcoon_material(good) is good

    cp = fd.constitutivelaw.Simcoon(
        "EPICP", props, tangent_mode=2, integrator="closest_point"
    )
    with pytest.raises(UnsupportedModelError, match="integrator"):
        check_simcoon_material(cp)

    min_ncp = fd.constitutivelaw.Simcoon("EPICP", props, tangent_mode=2, ncp="min")
    with pytest.raises(UnsupportedModelError, match="complementarity"):
        check_simcoon_material(min_ncp)

    custom = fd.constitutivelaw.Simcoon("EPICP", props, tangent_mode=2)
    custom.umat = lambda *a, **kw: None
    with pytest.raises(UnsupportedModelError, match="Custom UMAT"):
        check_simcoon_material(custom)

    class SubSimcoon(fd.constitutivelaw.Simcoon):
        def _call_umat(self, *args, **kwargs):
            return super()._call_umat(*args, **kwargs)

    sub = SubSimcoon("EPICP", props, tangent_mode=2)
    with pytest.raises(UnsupportedModelError, match="standard Simcoon"):
        check_simcoon_material(sub)
    assert check_simcoon_material(sub, allow_subclasses=True) is sub


def test_named_resident_solver_reuses_across_stages_and_blocks_broken_fallback(
    monkeypatch,
):
    reference = plate()
    solution = solve(reference)
    force = reference.get_ext_forces().copy()
    created = []

    StageAssembly = _tracked_resident_class(solution, force)

    def factory(problem, *, fallback="raise"):
        assert fallback == "raise"
        solver = StageAssembly(problem)
        problem.change_assembly(solver, update=False)
        created.append(solver)
        return solver

    monkeypatch.setattr("fedoo.problem.non_linear._load_solver", lambda *_: factory)

    pb = plate()
    right = pb.mesh.node_sets["right"]
    pb.bc.remove(list(pb.bc.list_all())[-1])
    stage1 = pb.bc.add("Dirichlet", right, "DispX", 0.5e-2)
    pb.set_nr_criterion("Force")
    run_stage(pb, "demo", t0=0.0, tmax=0.5)
    np.testing.assert_allclose(pb.get_dof_solution(), 0.5 * solution, atol=1e-12)

    pb.bc.remove(stage1)
    stage2 = pb.bc.add("Dirichlet", right, "DispX", 1e-2)
    run_stage(pb, "demo", t0=0.5)
    assert len(created) == 1
    np.testing.assert_allclose(pb.get_dof_solution(), solution, atol=1e-12)

    # A different configuration must fail before invoking the factory or losing history.
    with pytest.raises(RuntimeError, match="IncrementAssembly"):
        run_stage(
            pb, "demo", t0=1.0, tmax=1.5, increment_solver_options={"fallback": "cpu"}
        )
    with pytest.raises(RuntimeError, match="IncrementAssembly"):
        run_stage(pb, t0=1.0, tmax=1.5)
    run_stage(pb, "demo", t0=1.0, tmax=1.5)
    assert len(created) == 1

    pb.reset()
    pb.bc.remove(stage2)
    pb.bc.add("Dirichlet", right, "DispX", 0.5e-2)
    run_stage(pb, "demo", t0=0.0, tmax=0.5)
    assert len(created) == 2


def test_resident_rejects_reuse_after_invalidation_and_can_restart(monkeypatch):
    Resident = _plate_resident_class()
    created = []

    def factory(problem):
        resident = Resident(problem)
        problem.change_assembly(resident, update=False)
        created.append(resident)
        return resident

    monkeypatch.setattr("fedoo.problem.non_linear._load_solver", lambda *_: factory)
    problem = plate()
    run_stage(problem, "demo", tmax=0.5)
    accepted = problem.get_dof_solution().copy()
    problem.invalidate_increment_solver()
    for solver in ("demo", created[0]):
        with pytest.raises(RuntimeError, match="invalidated"):
            run_stage(problem, solver, t0=0.5)
    assert len(created) == 1 and created[0].commits == 1
    np.testing.assert_array_equal(problem.get_dof_solution(), accepted)

    problem.reset()
    run_stage(problem, "demo", t0=0.0)
    assert len(created) == 2 and created[1].commits == 2


@pytest.mark.parametrize("event", ["invalidate", "detach", "reset"])
def test_stale_resident_cannot_be_reattached_before_first_trial(event):
    problem = plate()
    resident = _plate_resident_class()(problem)
    problem.change_assembly(resident, update=False)
    if event == "detach":
        problem.change_assembly(resident.source, update=False)
    elif event == "reset":
        problem.reset()
    else:
        problem.invalidate_increment_solver()
    problem.change_assembly(resident, update=False)
    with pytest.raises(RuntimeError, match="invalidated"):
        run_stage(problem, resident)
    assert resident.commits == 0


def test_reused_direct_solver_can_validate_its_own_dependencies():
    problem = plate()
    Resident = _plate_resident_class()

    class Solver(Resident):
        def validate_reuse(self, pb):
            if self.source.weakform.constitutivelaw.E != 1e3:
                raise RuntimeError("stiffness changed")

    solver = Solver(problem)
    problem.change_assembly(solver, update=False)
    run_stage(problem, solver, tmax=0.5)
    solver.source.weakform.constitutivelaw.E *= 2
    with pytest.raises(RuntimeError, match="stiffness changed"):
        run_stage(problem, solver, t0=0.5)
    assert solver.commits == 1


def test_wrapped_resident_owns_rollback_and_commit():
    import functools

    ref = plate()
    solution = solve(ref)
    force = ref.get_ext_forces().copy()
    FixedResident = _tracked_resident_class(solution, force)

    class RejectOnceResident(FixedResident):
        def __init__(self, pb):
            super().__init__(pb)
            self.rejected = False

        def solve_trial(self, pb, limit, tolerance):
            if not self.rejected:
                self.rejected = True
                return None, limit
            return super().solve_trial(pb, limit, tolerance)

    pb4 = plate()
    res4 = RejectOnceResident(pb4)
    pb4.change_assembly(res4, update=False)
    run_stage(pb4, functools.partial(res4), update_dt=True)
    assert res4.rollbacks == 1
    assert res4.commits >= 2
    assert not res4.pending
    np.testing.assert_allclose(pb4.get_ext_forces(), force, atol=1e-12)


def test_tiny_prescribed_displacement_cannot_be_bypassed_by_zeros():
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(3, 3, elm_type="tri3")
    law = fd.constitutivelaw.ElasticIsotrop(1e3, 0.3)
    pb_ref = fd.problem.NonLinear(
        fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh, n_elm_gp=1)
    )
    pb_ref.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
    pb_ref.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 1e-15)
    pb_ref.set_solver("direct_scipy")
    pb_ref.set_nr_criterion("Force")
    exact = solve(pb_ref)

    pb = fd.problem.NonLinear(
        fd.Assembly.create(
            fd.weakform.StressEquilibrium(fd.constitutivelaw.ElasticIsotrop(1e3, 0.3)),
            mesh,
            n_elm_gp=1,
        )
    )
    pb.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
    pb.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 1e-15)
    pb.set_solver("direct_scipy")
    pb.set_nr_criterion("Force")

    # Zero displacement against prescribed 1e-15 must fail the constraint check.
    with pytest.raises(ValueError, match="violates constraints"):
        run_stage(pb, lambda p, m, t: (np.zeros(p.n_dof), 1), dt=1.0)

    # Exact tiny displacement passes both constraint and force checks.
    run_stage(pb, lambda p, m, t: (exact, 1), dt=1.0)
    np.testing.assert_allclose(pb.get_dof_solution(), exact, rtol=1e-14, atol=0.0)


def _plate_resident_class():
    reference = plate()
    solution = solve(reference)
    return _tracked_resident_class(solution, reference.get_ext_forces().copy())


def _tracked_resident_class(solution, force):
    class TrackedResident(IncrementAssembly):
        def __init__(self, pb, *, reject_reuse=False):
            super().__init__(pb)
            self.commits = 0
            self.rollbacks = 0
            self.reuse_calls = 0
            self.reject_reuse = reject_reuse

        def solve_trial(self, pb, limit, tolerance):
            _, _, predictor = displacement_data(pb)
            pull = pb.mesh.node_sets["right"][0]
            scale = predictor[pull] / solution[pull]
            self.force = scale * force
            return scale * solution, 1

        def internal_force(self):
            return self.force

        def accept(self, pb):
            self.commits += 1
            return {}

        def rollback(self, pb):
            self.rollbacks += 1
            super().rollback(pb)

        def validate_reuse(self, pb):
            self.reuse_calls += 1
            if self.reject_reuse:
                raise RuntimeError("reuse forbidden")

    return TrackedResident


def test_resident_wrapper_custom_hooks_rejected():
    TrackedResident = _plate_resident_class()

    pb_w = plate()
    res_w = TrackedResident(pb_w)
    pb_w.change_assembly(res_w, update=False)

    class CustomHookWrapper:
        def __call__(self, p, limit, tol):
            return res_w(p, limit, tol)

        def rollback(self, p):
            res_w.rollback(p)

    with pytest.raises(TypeError, match="separate commit or rollback"):
        run_stage(pb_w, CustomHookWrapper())
    assert res_w.commits == 0 and res_w.rollbacks == 0


@pytest.mark.parametrize("in_place", [True, False])
def test_resident_wrapper_tampered_displacement_rejected(in_place):
    TrackedResident = _plate_resident_class()
    pb_t = plate()
    res_t = TrackedResident(pb_t)
    pb_t.change_assembly(res_t, update=False)

    def tamper_free(p, limit, tol):
        disp, count = res_t(p, limit, tol)
        tampered = disp if in_place else disp.copy()
        tampered[p._dof_free] += 1.0
        return tampered, count

    with pytest.raises(ValueError, match="does not match"):
        run_stage(pb_t, tamper_free)
    assert res_t.commits == 0 and not res_t.pending


def test_resident_commit_override_is_rejected():
    with pytest.raises(TypeError, match="override accept"):

        class BadCommitResident(IncrementAssembly):
            def commit(self, pb):
                super().commit(pb)
                raise RuntimeError("late failure")

    TrackedResident = _plate_resident_class()
    pb = plate()
    res = TrackedResident(pb)
    pb.change_assembly(res, update=False)
    res.commit = lambda p: None
    with pytest.raises(TypeError, match="override accept"):
        run_stage(pb, res)


def test_named_partial_factory_runs_validate_reuse_and_blocks_post_reset_reattach(
    monkeypatch,
):
    import functools

    TrackedResident = _plate_resident_class()

    created_res = []

    def partial_factory(problem):
        r = TrackedResident(problem, reject_reuse=True)
        problem.change_assembly(r, update=False)
        created_res.append(r)
        return functools.partial(r)

    monkeypatch.setattr(
        "fedoo.problem.non_linear._load_solver", lambda *_: partial_factory
    )
    pb_n = plate()
    right_n = pb_n.mesh.node_sets["right"]
    pb_n.bc.remove(list(pb_n.bc.list_all())[-1])
    bc_n = pb_n.bc.add("Dirichlet", right_n, "DispX", 0.5e-2)
    run_stage(pb_n, "demo", t0=0.0, tmax=0.5)
    assert created_res[0].commits == 1 and created_res[0].reuse_calls == 0
    pb_n.bc.remove(bc_n)
    pb_n.bc.add("Dirichlet", right_n, "DispX", 1e-2)
    with pytest.raises(RuntimeError, match="reuse forbidden"):
        run_stage(pb_n, "demo", t0=0.5)
    assert created_res[0].reuse_calls == 1

    pb_r = plate()
    res_r = TrackedResident(pb_r)
    pb_r.change_assembly(res_r, update=False)
    run_stage(pb_r, res_r, t0=0.0, tmax=0.5)
    pb_r.reset()
    pb_r.change_assembly(res_r, update=False)
    with pytest.raises(RuntimeError, match="invalidated"):
        run_stage(pb_r, res_r, t0=0.0, tmax=0.5)


def test_total_lagrangian_simcoon_models_initialize_cleanly():
    for dim, elm in (("2Dplane", "tri3"), ("3D", "hex8")):
        fd.ModelingSpace(dim)
        mesh_tl = (
            fd.mesh.rectangle_mesh(3, 3, elm_type=elm)
            if dim == "2Dplane"
            else fd.mesh.box_mesh(2, 2, 2, elm_type=elm)
        )
        props = np.array([210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0])
        for umat_name, p_arr in (("ELISO", props[:3]), ("EPICP", props)):
            law_tl = fd.constitutivelaw.Simcoon(umat_name, p_arr, tangent_mode=2)
            wf_tl = fd.weakform.StressEquilibrium(law_tl, nlgeom="TL")
            asm_tl = fd.Assembly.create(wf_tl, mesh_tl)
            ref_tl = fd.problem.NonLinear(
                fd.Assembly.create(
                    fd.weakform.StressEquilibrium(
                        fd.constitutivelaw.Simcoon(umat_name, p_arr, tangent_mode=2),
                        nlgeom="TL",
                    ),
                    mesh_tl,
                ),
                nlgeom="TL",
            )
            ref_tl.bc.add("Dirichlet", mesh_tl.node_sets["left"], "Disp", 0.0)
            ref_tl.bc.add("Dirichlet", mesh_tl.node_sets["right"], "DispX", 1e-4)
            ref_tl.set_solver("direct_scipy")
            ref_tl.set_nr_criterion("Force")
            run_stage(ref_tl, dt=1.0)
            sol_tl = ref_tl.get_dof_solution().copy()
            f_tl = ref_tl.get_ext_forces().copy()

            pb_tl = fd.problem.NonLinear(asm_tl, nlgeom="TL")
            pb_tl.bc.add("Dirichlet", mesh_tl.node_sets["left"], "Disp", 0.0)
            pb_tl.bc.add("Dirichlet", mesh_tl.node_sets["right"], "DispX", 1e-4)
            pb_tl.set_solver("direct_scipy")
            pb_tl.set_nr_criterion("Force")

            class TLResident(IncrementAssembly):
                def solve_trial(self, pb, limit, tolerance, _s=sol_tl, _f=f_tl):
                    self.force = _f
                    return _s, 1

                def internal_force(self):
                    return self.force

                def accept(self, pb):
                    return {}

            res_tl = TLResident(pb_tl)
            pb_tl.change_assembly(res_tl, update=False)
            run_stage(pb_tl, res_tl, dt=1.0)
            np.testing.assert_allclose(pb_tl.get_dof_solution(), sol_tl, atol=1e-12)


def test_overflowing_displacement_increment_is_rejected():
    class HugeSwingResident(IncrementAssembly):
        def __init__(self, pb):
            super().__init__(pb)
            self.step = 0

        def solve_trial(self, pb, limit, tolerance):
            _, _, predictor = displacement_data(pb)
            disp = predictor.copy()
            sign = 1.0 if self.step == 0 else -1.0
            disp[pb._dof_free] = sign * 1e308
            self.step += 1
            return disp, 1

        def internal_force(self):
            f = np.zeros(self.problem.n_dof)
            f[self.problem._dof_slave] = 1.0
            return f

        def accept(self, pb):
            return {}

    pb = plate()
    res = HugeSwingResident(pb)
    pb.change_assembly(res, update=False)
    with pytest.raises(ValueError, match="overflowed"):
        run_stage(pb, res)


def test_host_only_solve_handles_structured_and_longdouble_scalars():
    pb_host = plate()
    struct_dt = np.dtype([("tag", "i4"), ("vec", "f8", 2), ("ld", np.longdouble)])
    law = pb_host.assembly.weakform.constitutivelaw
    law.E = np.longdouble(1e3)
    law.extra_c = np.clongdouble(1.0 + 2.0j)
    law.meta = np.array((1, [2.0, 3.0], np.longdouble(4.5)), dtype=struct_dt)[()]
    run_stage(pb_host)
    assert pb_host.time == 1.0


def test_initial_statev_after_resident_install_is_rejected():
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(3, 3, elm_type="tri3")
    props = np.array([210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0])
    law = fd.constitutivelaw.Simcoon("EPICP", props, tangent_mode=2)
    asm = fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh, n_elm_gp=1)
    pb = fd.problem.NonLinear(asm)
    pb.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
    pb.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 1e-4)
    pb.set_nr_criterion("Force")

    class DummyResident(IncrementAssembly):
        def solve_trial(self, pb, limit, tolerance):
            return np.zeros(pb.n_dof), 1

        def internal_force(self):
            return np.zeros(self.problem.n_dof)

        def accept(self, pb):
            return {}

    res = DummyResident(pb)
    pb.change_assembly(res, update=False)
    law.set_initial_statev(asm, "P", 0.125)
    with pytest.raises(RuntimeError, match="configuration changed|Initial material"):
        run_stage(pb, res)

    # Direct pre-initialization sv mutation without _initial_statev_components is also caught.
    pb2 = plate()
    res2 = DummyResident(pb2)
    pb2.change_assembly(res2, update=False)
    pb2.assembly.source.sv["Stress"] = np.ones((6, pb2.assembly.source.n_gauss_points))
    with pytest.raises(RuntimeError, match="Initial material"):
        run_stage(pb2, res2)


def test_masked_trial_internal_forces_and_displacement_are_rejected():
    ref = plate()
    solution = solve(ref)

    class MaskedForceResident(IncrementAssembly):
        def solve_trial(self, pb, limit, tolerance):
            _, _, predictor = displacement_data(pb)
            wrong = predictor.copy()
            wrong[pb._dof_free] = 123.0
            return wrong, 1

        def internal_force(self):
            data = np.zeros(self.problem.n_dof)
            data[self.problem._dof_slave] = 1.0
            mask = np.zeros(self.problem.n_dof, dtype=bool)
            mask[self.problem._dof_free] = True
            return np.ma.MaskedArray(data, mask=mask)

        def accept(self, pb):
            return {}

    pb = plate()
    res = MaskedForceResident(pb)
    pb.change_assembly(res, update=False)
    with pytest.raises(ValueError, match="masked"):
        run_stage(pb, res)
    assert not res.pending

    # Masked trial displacement is also rejected.
    pb2 = plate()
    masked_u = np.ma.MaskedArray(solution.copy(), mask=np.zeros(pb2.n_dof, dtype=bool))
    with pytest.raises(ValueError, match="masked"):
        run_stage(pb2, lambda p, m, t: (masked_u, 1), dt=1.0)


def test_external_solver_rejects_invalid_norm_type():
    ref = plate()
    exact = solve(ref)

    for bad_norm in (-1, -np.inf, 0, 0.5, np.nan, True, "fro", 10**400):
        pb = plate()
        pb.nr_parameters["norm_type"] = bad_norm
        with pytest.raises(ValueError, match="norm order"):
            run_stage(pb, lambda p, m, t: (np.full(p.n_dof, 1000.0), 1))

    for good_norm in (None, 1, 2, np.inf):
        pb = plate()
        pb.nr_parameters["norm_type"] = good_norm
        run_stage(pb, lambda p, m, t: (exact, 1), dt=1.0)
        np.testing.assert_allclose(pb.get_dof_solution(), exact, atol=1e-12)


def _loaded_plate(mesh, law, displacement):
    assembly = fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh, n_elm_gp=1)
    problem = fd.problem.NonLinear(assembly)
    problem.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
    problem.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", displacement)
    problem.set_nr_criterion("Force")
    return problem


class ReplayStages(IncrementAssembly):
    """Replay a host solve to test stage reuse independently of the plugin."""

    def __init__(self, problem, stages):
        super().__init__(problem)
        self.stages = iter(stages)

    def solve_trial(self, pb, limit, tolerance):
        solution, self.force = next(self.stages)
        return solution, 1

    def internal_force(self):
        return self.force

    def accept(self, pb):
        return {}


def _reference_stages(mesh, law, displacement):
    reference = _loaded_plate(mesh, law, displacement)
    reference.set_solver("direct_scipy")
    stages = []
    for start in (0.0, 0.5):
        run_stage(reference, t0=start, tmax=start + 0.5)
        stages.append(
            (reference.get_dof_solution().copy(), reference.get_ext_forces().copy())
        )
    return stages


def _replay_problem(mesh, law, stages, displacement=1e-4):
    problem = _loaded_plate(mesh, law, displacement)
    problem.change_assembly(ReplayStages(problem, stages), update=False)
    return problem


def _check_stages(problem, stages):
    for start, (solution, _) in zip((0.0, 0.5), stages, strict=True):
        run_stage(problem, problem.assembly, t0=start, tmax=start + 0.5)
        np.testing.assert_allclose(problem.get_dof_solution(), solution, atol=1e-12)


def _two_stage_eliso_reference():
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(3, 3, elm_type="tri3")
    props = np.array([210000.0, 0.3, 0.0])
    law = fd.constitutivelaw.Simcoon("ELISO", props)
    return mesh, props, _reference_stages(mesh, law, 1e-4)


def test_native_simcoon_and_modular_pass_resident_install_and_reuse():
    import simcoon

    mesh, props, stages = _two_stage_eliso_reference()

    # Built-in ELISO and modular MODUL laws succeed across two resident stages
    # under both stock Simcoon 2.7.1 and forked Simcoon.
    laws = [
        fd.constitutivelaw.Simcoon("ELISO", props),
        fd.constitutivelaw.Simcoon.from_modular(
            simcoon.modular.elastic_model(210000.0, 0.3)
        ),
    ]
    for law in laws:
        _check_stages(_replay_problem(mesh, law, stages), stages)
        law.umat = simcoon.umat
        _check_stages(_replay_problem(mesh, law, stages), stages)

    # Announce in-place changes to a modular material before editing it.
    mod_law = fd.constitutivelaw.Simcoon.from_modular(
        simcoon.modular.elastic_model(210000.0, 0.3)
    )
    pb_mod = _replay_problem(mesh, mod_law, stages)
    run_stage(pb_mod, pb_mod.assembly, t0=0.0, tmax=0.5)
    pb_mod.invalidate_increment_solver()
    mod_law.modular_material._elasticity = simcoon.modular.IsotropicElasticity(
        420000.0, 0.3
    )
    with pytest.raises(RuntimeError, match="invalidated"):
        run_stage(pb_mod, pb_mod.assembly, t0=0.5)


def test_modular_hardening_models_pass_two_stage_resident_solve():
    import simcoon.modular as sm

    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(3, 3, elm_type="tri3")
    el = sm.IsotropicElasticity(210000.0, 0.3)
    models = [
        sm.ModularMaterial(
            el,
            [
                sm.Plasticity(
                    sigma_Y=250.0,
                    isotropic_hardening=sm.LinearIsotropicHardening(1000.0),
                )
            ],
        ),
        sm.ModularMaterial(
            el,
            [
                sm.Plasticity(
                    sigma_Y=250.0,
                    kinematic_hardening=sm.ChabocheHardening(
                        terms=((5000.0, 50.0), (1000.0, 5.0))
                    ),
                )
            ],
        ),
        sm.ModularMaterial(
            el,
            [
                sm.Plasticity(
                    sigma_Y=250.0,
                    isotropic_hardening=sm.CombinedVoceHardening(
                        terms=((100.0, 10.0), (50.0, 2.0))
                    ),
                )
            ],
        ),
        sm.viscoelastic_model(210000.0, 0.3, [(50000.0, 0.3, 1e4, 1e4)]),
    ]
    for model in models:
        reference = fd.constitutivelaw.Simcoon.from_modular(model)
        stages = _reference_stages(mesh, reference, 5e-3)
        law = fd.constitutivelaw.Simcoon.from_modular(model)
        _check_stages(_replay_problem(mesh, law, stages, 5e-3), stages)


def test_named_solver_cache_is_shallow_and_invalidated_on_request(monkeypatch):
    solution = solve(plate())
    selected = []

    class Handle:
        def __eq__(self, other):
            raise AssertionError("plugin objects must not be compared")

    def factory(problem, *, device, handle, flag):
        selected.append((handle, flag))
        return Trial(solution)

    monkeypatch.setattr("fedoo.problem.non_linear._load_solver", lambda *_: factory)
    problem = plate()
    options = dict(device="cpu", handle=Handle(), flag=True)

    def stage(i):
        run_stage(
            problem,
            "demo",
            t0=i / 2,
            tmax=(i + 1) / 2,
            increment_solver_options=options,
        )

    stage(0)
    stage(1)
    assert len(selected) == 1
    options["flag"] = 1  # True == 1, but the factory can distinguish them.
    stage(2)
    options["handle"] = Handle()
    stage(3)
    assert len(selected) == 3
    problem.invalidate_increment_solver()
    options["handle"].precision = "double"
    stage(4)
    assert len(selected) == 4
    run_stage(problem, t0=2.5, tmax=3.0)
    stage(6)
    assert len(selected) == 5


@pytest.mark.parametrize("resident", [False, True])
@pytest.mark.parametrize("when", ["trial", "residual"])
def test_invalidation_rolls_back_before_commit(monkeypatch, resident, when):
    reference = plate()
    solution = solve(reference)
    problem = plate()
    if resident:
        Resident = _tracked_resident_class(solution, reference.get_ext_forces().copy())
        owner = Resident(problem)
        problem.change_assembly(owner, update=False)
    else:
        owner = Trial(solution)

    def trial(pb, limit, tolerance):
        result = owner(pb, limit, tolerance)
        if when == "trial":
            pb.invalidate_increment_solver()
        return result

    if when == "residual":
        compute_error = problem.compute_nr_error

        def invalidate_after_check():
            error = compute_error()
            problem.invalidate_increment_solver()
            return error

        monkeypatch.setattr(problem, "compute_nr_error", invalidate_after_check)
    if not resident:
        trial.commit = owner.commit
        trial.rollback = owner.rollback
    with pytest.raises(RuntimeError, match="invalidated"):
        run_stage(problem, trial)
    assert problem.time == 0 and owner.commits == 0
    assert (owner.rollbacks if resident else owner.rejections) == 1
    np.testing.assert_array_equal(problem.get_dof_solution(), 0)


def test_user_material_needs_no_introspection_or_fingerprint():
    class Experiment(fd.constitutivelaw.ElasticIsotrop):
        def configuration_fingerprint(self):
            raise AssertionError("Fedoo must not inspect user law dependencies")

    problem = plate()
    problem.assembly.weakform.constitutivelaw = Experiment(1e3, 0.3)
    solver = _plate_resident_class()(problem)
    problem.change_assembly(solver, update=False)
    run_stage(problem, solver)
    assert solver.commits == 2


def test_mesh_alias_change_between_trials_stops_before_second_commit():
    reference = plate()
    solution = solve(reference)
    Resident = _tracked_resident_class(solution, reference.get_ext_forces().copy())
    pb = plate()
    alias = pb.mesh.nodes.view()
    resident = Resident(pb)
    pb.change_assembly(resident, update=False)

    def mutate(problem):
        problem.invalidate_increment_solver()
        alias[0, 0] = np.nextafter(alias[0, 0], np.inf)

    with pytest.raises(RuntimeError, match="invalidated"):
        solve(pb, resident, callback=mutate, exec_callback_at_each_iter=True)
    assert resident.commits == 1
    np.testing.assert_allclose(pb.get_dof_solution(), 0.5 * solution, atol=1e-12)


def test_resident_cannot_be_attached_to_a_different_problem():
    resident = IncrementAssembly(plate())
    other = plate()
    other.change_assembly(resident, update=False)
    with pytest.raises(RuntimeError, match="different problem"):
        run_stage(other, resident)
