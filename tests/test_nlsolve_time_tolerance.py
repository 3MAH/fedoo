"""The end-of-analysis tolerance of nlsolve is relative to the simulated span."""

import numpy as np
import pytest

import fedoo as fd


@pytest.mark.parametrize("tmax", [1.0, 2e-8, 1e-8, 1e-12, 1e6])
def test_the_whole_load_is_applied_whatever_the_time_scale(tmax):
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=2, ny=2, nz=2, elm_type="hex8")
    material = fd.constitutivelaw.ElasticIsotrop(100.0, 0.2)
    assembly = fd.Assembly.create(fd.weakform.StressEquilibrium(material), mesh)
    pb = fd.problem.NonLinear(assembly)
    pb.set_solver("direct_scipy")
    loaded = mesh.find_nodes("X", 1)
    pb.bc.add("Dirichlet", mesh.find_nodes("X", 0), "Disp", 0)
    pb.bc.add("Dirichlet", loaded, "DispX", 0.01)
    pb.nlsolve(dt=tmax / 2, tmax=tmax, update_dt=False, print_info=0)
    assert pb.time == pytest.approx(tmax, rel=1e-7)
    np.testing.assert_allclose(pb.get_disp("DispX")[loaded], 0.01, rtol=1e-7)
