import numpy as np

import fedoo as fd


def test_energy_damping_survives_consecutive_nlsolve():
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=3, ny=3, nz=3)
    material = fd.constitutivelaw.ElasticIsotrop(10.0, 0.3)
    damping = fd.weakform.ArtificialDamping(c_stab=2e-4, energy_fraction=True)
    wf = fd.weakform.StressEquilibrium(material, nlgeom="UL") + damping
    solid = fd.Assembly.create(wf, mesh)
    pb = fd.problem.NonLinear(solid)
    bottom = mesh.find_nodes("Z", mesh.bounding_box.zmin)
    top = mesh.find_nodes("Z", mesh.bounding_box.zmax)
    pb.bc.add("Dirichlet", bottom, "Disp", 0)
    drive = pb.bc.add("Dirichlet", top, "DispZ", -0.1)
    pb.nlsolve(dt=0.25, tmax=1.0, print_info=0)
    pb.bc.remove(drive)
    pb.bc.add("Dirichlet", top, "DispZ", -0.1, start_value=-0.1)
    pb.nlsolve(dt=0.25, t0=1.0, tmax=2.0, print_info=0)
    np.testing.assert_allclose(pb.get_disp("DispZ")[top], -0.1, atol=1e-10)
