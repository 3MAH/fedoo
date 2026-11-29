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

import fedoo as fd

try:
    from tests.test_poromech_terzaghi import _build_column_problem
except ImportError:  # run directly from the tests directory
    from test_poromech_terzaghi import _build_column_problem


def _consolidate(tol, name_suffix):
    L = 1.0
    delta = -1.0e-4
    dt_load = 1.0e-3
    dt_hold = 1.0
    t_load = 2 * dt_load
    t_end = t_load + 5 * dt_hold

    pb, _, _, top, bottom, side_x, side_y = _build_column_problem(
        L=L, use_simple=True, name_suffix=name_suffix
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


def test_prediction_uses_tangent_of_new_time_step():
    p_load_ref, p_end_ref = _consolidate(tol=1e-8, name_suffix="_dt_ref")
    # tol=1: the Displacement error is below 1 by construction, so every
    # increment is accepted on its prediction
    p_load, p_end = _consolidate(tol=1.0, name_suffix="_dt_pred")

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


if __name__ == "__main__":
    import pytest

    pytest.main([__file__])
