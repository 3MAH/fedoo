"""Global unknowns (mean strain of a periodic cell) in a nonlinear problem."""

import numpy as np
import pytest

import fedoo as fd


def _periodic_cell(initial_field_first):
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=3, ny=3, nz=3, elm_type="hex8")
    material = fd.constitutivelaw.ElasticIsotrop(100, 0.2)
    assembly = fd.Assembly.create(fd.weakform.StressEquilibrium(material), mesh)
    pb = fd.problem.NonLinear(assembly)
    pb.set_solver("direct_scipy")
    if initial_field_first:
        pb.set_dof("Disp", 0.0)
    pb.bc.add(fd.constraint.PeriodicBC("small_strain"))
    pb.bc.add("Dirichlet", mesh.nearest_node(mesh.bounding_box.center), "Disp", 0)
    pb.bc.add("Dirichlet", "E_xx", 0.01)
    for name in ("E_xy", "E_xz", "E_yz"):
        pb.bc.add("Dirichlet", name, 0)
    if not initial_field_first:
        pb.set_dof("Disp", 0.0)
    return pb


def test_initial_field_can_be_set_before_the_global_unknowns_exist():
    solutions = []
    for initial_field_first in (True, False):
        pb = _periodic_cell(initial_field_first)
        pb.nlsolve(dt=1.0, tmax=1.0, update_dt=False, print_info=0)
        solutions.append(pb.get_dof_solution().copy())
    assert solutions[0].shape == solutions[1].shape
    np.testing.assert_allclose(solutions[0], solutions[1], atol=1e-14)
    # free lateral mean strains of a uniaxial stretch
    np.testing.assert_allclose(pb.get_dof_solution("E_yy"), -0.2 * 0.01, rtol=1e-8)


@pytest.mark.parametrize("name", ["MeanStrain", "E_yy"])
def test_max_increment_accepts_global_unknowns(name):
    pb = _periodic_cell(False)
    pb.nlsolve(dt=0.5, tmax=1.0, print_info=0, max_increment={name: 1.0})
    np.testing.assert_allclose(pb.get_dof_solution("E_yy"), -0.2 * 0.01, rtol=1e-8)
    # the lateral strain changes by 1e-3 per half step: a lower limit cuts it
    pb = _periodic_cell(False)
    with pytest.raises(RuntimeError, match="max_increment"):
        pb.nlsolve(
            dt=0.5, tmax=1.0, update_dt=False, print_info=0, max_increment={name: 5e-4}
        )
    with pytest.raises(ValueError, match="unknown variable"):
        _periodic_cell(False).nlsolve(dt=0.5, tmax=1.0, max_increment={"Nothing": 1.0})
