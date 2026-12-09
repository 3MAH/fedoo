import numpy as np
import pytest

import fedoo as fd


def _bar_assembly():
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(4, 2, 0, 1, 0, 1, elm_type="quad4")
    material = fd.constitutivelaw.ElasticIsotrop(100, 0.3)
    return fd.Assembly.create(fd.weakform.StressEquilibrium(material), mesh)


def _loaded_bar(assembly, problem_type=fd.problem.NonLinear):
    problem = problem_type(assembly)
    problem.bc.add("Dirichlet", assembly.mesh.find_nodes("X", 0), "Disp", 0)
    problem.bc.add("Neumann", assembly.mesh.find_nodes("X", 1), "DispX", 1.0)
    return problem


@pytest.mark.parametrize(
    "elastic_option",
    [None, "adaptive_stiffness", "elastic_initial_guess", "force_elastic_stiffness"],
)
def test_start_assembles_only_what_the_solver_needs(monkeypatch, elastic_option):
    assembly = _bar_assembly()
    problem = _loaded_bar(assembly)
    options = {elastic_option: True} if elastic_option else {}
    problem.set_nr_criterion(**options)
    set_start = assembly.set_start
    start_modes = []

    def record_start(pb, compute="all"):
        start_modes.append(compute)
        set_start(pb, compute)

    monkeypatch.setattr(assembly, "set_start", record_start)
    problem.nlsolve(dt=0.1, tmax=0.2, update_dt=False, print_info=0)

    first_mode = (
        "vector"
        if elastic_option in ("elastic_initial_guess", "force_elastic_stiffness")
        else "all"
    )
    assert start_modes == [first_mode, "vector", "vector"]

    class InheritedStart(fd.problem.NonLinear):
        pass

    reference_assembly = _bar_assembly()
    reference = _loaded_bar(reference_assembly, InheritedStart)
    reference.set_nr_criterion(**options)
    reference_set_start = reference_assembly.set_start
    reference_modes = []
    callback_times = []

    def record_reference_start(pb, compute="all"):
        reference_modes.append(compute)
        reference_set_start(pb, compute)

    monkeypatch.setattr(reference_assembly, "set_start", record_reference_start)
    reference.nlsolve(
        dt=0.1,
        tmax=0.2,
        update_dt=False,
        print_info=0,
        callback=lambda pb: callback_times.append(pb.time),
    )
    assert reference_modes == start_modes
    assert callback_times == pytest.approx([0.1, 0.2])
    np.testing.assert_allclose(problem.get_dof_solution(), reference.get_dof_solution())


def test_set_start_override_receives_the_requested_assembly_mode():
    class CustomStart(fd.problem.NonLinear):
        def set_start(self, save_results=False, callback=None, *, compute="all"):
            calls.append(compute)
            super().set_start(save_results, callback, compute=compute)

    calls = []
    problem = _loaded_bar(_bar_assembly(), CustomStart)
    problem.nlsolve(dt=0.1, tmax=0.2, update_dt=False, print_info=0)
    assert calls == ["all", "vector", "vector"]


def test_mixed_assembly_sum_forwards_residual_only_start(monkeypatch):
    assembly = _bar_assembly()
    pressure = fd.constraint.Pressure.from_nodes(
        assembly.mesh, assembly.mesh.find_nodes("Y", 1), 0.5
    )
    set_start = assembly.set_start
    modes = []

    def record_start(pb, compute="all"):
        modes.append(compute)
        set_start(pb, compute=compute)

    monkeypatch.setattr(assembly, "set_start", record_start)
    problem = _loaded_bar(assembly + pressure)
    problem.nlsolve(dt=0.1, tmax=0.2, update_dt=False, print_info=0)

    assert modes == ["all", "vector", "vector"]
    assert pressure.weakform.pressure == pytest.approx(0.5 * problem.t_fact)


@pytest.mark.parametrize("energy_fraction", [True, False])
def test_damping_prepares_matrix_and_residual_in_one_pass(monkeypatch, energy_fraction):
    assembly = _bar_assembly()
    damping = fd.weakform.ArtificialDamping(
        c_stab=0.05, energy_fraction=energy_fraction
    )
    damping_assembly = fd.Assembly.create(damping, assembly.mesh)
    combined = fd.AssemblySum([assembly + damping_assembly])
    problem = _loaded_bar(combined)
    predict = problem.elastic_prediction
    assemble = combined.current.assemble_global_mat
    coefficients = []
    matrix_assemblies = []

    def check_prediction():
        coefficients.append(damping._c_stab)
        prepared_matrix = combined.current.global_matrix
        n_before = len(matrix_assemblies)
        predict()
        assert len(matrix_assemblies) == n_before
        assert problem.get_A() is prepared_matrix

    def record_assembly(compute="all"):
        if compute == "matrix":
            matrix_assemblies.append(compute)
        assemble(compute)

    monkeypatch.setattr(combined.current, "assemble_global_mat", record_assembly)
    monkeypatch.setattr(problem, "elastic_prediction", check_prediction)
    if energy_fraction:
        problem.nlsolve(dt=0.1, tmax=0.2, update_dt=False, print_info=0)
    else:
        problem.nlsolve(dt=0.1, tmax=0.1, update_dt=False, print_info=0)
        previous_matrix = problem.get_A()
        problem.nlsolve(dt=0.05, t0=0.1, tmax=0.15, update_dt=False, print_info=0)
        assert problem.get_A() is not previous_matrix

    assert len(coefficients) == 2
    if energy_fraction:
        assert coefficients[1] > coefficients[0]
