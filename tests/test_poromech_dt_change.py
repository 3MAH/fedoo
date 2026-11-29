"""Poromechanics tangent after a change of time step.

The fluid mass balance couples the pore pressure to the volumetric strain
through ``alpha / dt``: the tangent matrix depends on the time step. The
prediction of a new increment reuses the matrix of the previous one, so it
must be refreshed when the time step changes. Otherwise an increment accepted
on its prediction drains the fluid as if it lasted the previous time step.

The test loads a Terzaghi column with a short time step, then lets it
consolidate with a time step 1000 times larger. The problem is linear, so the
prediction of each increment is exact: accepting it (``tol=1``) must give the
same pore pressure as a converged solve.
"""

import numpy as np
import pytest

import fedoo as fd

try:
    from tests.test_poromech_terzaghi import _build_column_problem
except ImportError:  # run directly from the tests directory
    from test_poromech_terzaghi import _build_column_problem


def _consolidate(tol, name_suffix, use_simple=True):
    L = 1.0
    delta = -1.0e-4
    dt_load = 1.0e-3
    dt_hold = 1.0
    t_load = 2 * dt_load
    t_end = t_load + 5 * dt_hold

    pb, _, _, top, bottom, side_x, side_y = _build_column_problem(
        L=L, use_simple=use_simple, name_suffix=name_suffix
    )
    pb.set_nr_criterion("Displacement", tol=tol, max_subiter=25)

    pb.bc.add("Dirichlet", side_x, "DispX", 0.0)
    pb.bc.add("Dirichlet", side_y, "DispY", 0.0)
    pb.bc.add("Dirichlet", bottom, "DispZ", 0.0)
    pb.bc.add("Dirichlet", top, "DispZ", delta)  # ramped, then held
    pb.bc.add("Dirichlet", top, "PorePressure", 0.0)

    pb.nlsolve(dt=dt_load, t0=0.0, tmax=t_load, update_dt=False, print_info=0)
    p_load = float(np.mean(pb.get_dof_solution("PorePressure")[bottom]))
    pb.nlsolve(dt=dt_hold, t0=t_load, tmax=t_end, update_dt=False, print_info=0)
    p_end = float(np.mean(pb.get_dof_solution("PorePressure")[bottom]))
    return p_load, p_end


@pytest.mark.parametrize("use_simple", [True, False], ids=["simple", "mixed"])
def test_prediction_uses_tangent_of_new_time_step(use_simple):
    suffix = "_simple" if use_simple else "_mixed"
    p_load_ref, p_end_ref = _consolidate(1e-8, "_dt_ref" + suffix, use_simple)
    # tol=1: the Displacement error is below 1 by construction, so every
    # increment is accepted on its prediction
    p_load, p_end = _consolidate(1.0, "_dt_pred" + suffix, use_simple)

    assert p_load_ref > 0.0
    # the column drains significantly during the hold
    assert p_end_ref < 0.8 * p_load_ref
    assert np.isclose(p_load, p_load_ref, rtol=1e-6)
    assert np.isclose(p_end, p_end_ref, rtol=1e-6), (
        "prediction after a time step change does not match the converged "
        f"solution: {p_end:g} vs {p_end_ref:g} (pressure after loading: "
        f"{p_load_ref:g})"
    )


def test_weakform_declares_dt_dependent_tangent():
    fd.ModelingSpace("3D")
    skeleton = fd.constitutivelaw.ElasticIsotrop(1.0e6, 0.3)
    fluid = fd.constitutivelaw.PoroFluidProperties(permeability=1.0e-7)
    poro = fd.weakform.PoroMechanicsSimple(skeleton, fluid)
    assert poro.tangent_depends_on_dt
    assert not fd.weakform.StressEquilibrium(skeleton).tangent_depends_on_dt
    # the flag belongs to the weak form holding the time-dependent term
    with pytest.raises(AttributeError, match="sum of weak forms"):
        poro.tangent_depends_on_dt = False


def test_problem_detects_dt_dependent_tangent():
    pb = _build_column_problem(use_simple=True, name_suffix="_dt_detect")[0]
    assert pb._tangent_depends_on_dt()

    mesh = fd.mesh.box_mesh(nx=2, ny=2, nz=2, elm_type="hex8")
    skeleton = fd.constitutivelaw.ElasticIsotrop(1.0e6, 0.3)
    wf = fd.weakform.StressEquilibrium(skeleton)
    pb_meca = fd.problem.NonLinear(fd.Assembly.create(wf, mesh))
    assert not pb_meca._tangent_depends_on_dt()


def test_time_step_change_ignores_round_off():
    pb = _build_column_problem(use_simple=True, name_suffix="_dt_round")[0]
    # a constant time step of 0.1 as computed by nlsolve (next_time - time)
    pb._dtime_prev = 0.1
    pb.dtime = 0.30000000000000004 - 0.2
    assert pb.dtime != pb._dtime_prev
    assert not pb._time_step_changed()
    pb.dtime = 0.125
    assert pb._time_step_changed()
    pb._dtime_prev = 0  # first increment
    assert pb._time_step_changed()


if __name__ == "__main__":
    import pytest

    pytest.main([__file__])
