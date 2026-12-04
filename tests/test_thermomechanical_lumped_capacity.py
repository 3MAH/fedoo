"""Opt-in lumped heat capacity of the coupled thermo-mechanical material.

``HeatEquation(material, lumped_capacity=True)`` adds
``(M_L - M_C) (T - T_n) / dt`` to the heat row, with the constant
``rho * c_p`` of the material: tangent and residual stay consistent with
each other, and a thermal shock no longer undershoots on linear elements.
"""

import numpy as np
import pytest

import fedoo as fd

RHO, CAPACITY, CONDUCTIVITY = 1.0, 2.0, 1.0
LAWS = {
    "ELISO": ([RHO, CAPACITY, 100, 0.2, 0.001], 1),
    "EPICP": ([RHO, CAPACITY, 100, 0.2, 0.001, 2.0, 30.0, 0.5], 8),
}


def _problem(mesh, nlgeom, lumped, umat="ELISO", dynamic=False, alpha=None):
    props, n_statev = LAWS[umat]
    props = list(props)
    if alpha is not None:
        props[4] = alpha
    material = fd.constitutivelaw.SimcoonThermoMechanical(
        umat, props, CONDUCTIVITY, n_statev=n_statev, reference_temperature=300
    )
    heat = fd.weakform.HeatEquation(
        material, nlgeom="TL" if nlgeom else None, lumped_capacity=lumped
    )
    wf = fd.weakform.StressEquilibrium(material, nlgeom=nlgeom) + heat
    assembly = fd.Assembly.create(wf, mesh)
    pb = fd.problem.NonLinear(assembly)
    pb.set_solver("direct_scipy")
    pb.set_time_integrator(fd.time.FIRST_ORDER, fd.time.BackwardEuler())
    if dynamic:
        pb.set_time_integrator(fd.time.SECOND_ORDER, fd.time.Newmark())
    pb.set_dof("Temp", 300.0)
    return pb, assembly


def _mesh(dimension, elm_type=None):
    fd.Assembly.delete_memory()
    fd.ModelingSpace(dimension)
    if dimension == "3D":
        return fd.mesh.box_mesh(nx=2, ny=2, nz=2, elm_type=elm_type or "hex8")
    return fd.mesh.rectangle_mesh(nx=3, ny=2, elm_type=elm_type or "quad4")


def _system(pb, assembly, dt=0.2, strain=0.05):
    """Matrix and residual at a sheared, heated trial state."""
    pb.initialize()
    pb.dtime = dt
    pb.set_start()
    rng = np.random.default_rng(17)
    n, trial = pb.mesh.n_nodes, np.zeros(pb.n_dof)
    gradient = strain * np.array([[1.0, 0.8, 0.2], [0.3, -0.4, 0.1], [0.1, 0.3, 0.5]])
    ndim = pb.mesh.ndim
    for i, axis in enumerate("XYZ"[:ndim]):
        rank = pb.space.variable_rank("Disp" + axis)
        trial[rank * n : (rank + 1) * n] = (gradient[:ndim, :ndim] @ pb.mesh.nodes.T)[i]
    rank = pb.space.variable_rank("Temp")
    thermal = np.arange(rank * n, (rank + 1) * n)
    trial[thermal] = 4 + 3 * pb.mesh.nodes[:, 0] + rng.normal(size=n)
    pb._dU = trial.copy()
    pb.update()
    return trial, thermal, assembly.current.get_global_matrix().copy()


@pytest.mark.parametrize("nlgeom", [False, "TL", "UL"])
@pytest.mark.parametrize("umat", ["ELISO", "EPICP"])
@pytest.mark.parametrize("dimension", ["3D", "2Dplane"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_four_blocks_match_residual_derivatives_with_a_lumped_capacity(
    nlgeom, umat, dimension, dynamic
):
    pb, assembly = _problem(_mesh(dimension), nlgeom, True, umat, dynamic)
    trial, thermal, tangent = _system(pb, assembly)
    mechanical = np.setdiff1d(np.arange(pb.n_dof), thermal)
    rng = np.random.default_rng(13)
    for indices in (mechanical, thermal):
        direction = np.zeros(pb.n_dof)
        direction[indices] = rng.normal(size=len(indices))
        h, residual = 1e-6, []
        for sign in (1, -1):
            pb._dU = trial + sign * h * direction
            pb.update(compute="vector")
            residual.append(-pb.get_D().copy())
        actual, expected = (residual[0] - residual[1]) / (2 * h), tangent @ direction
        for block in (mechanical, thermal):
            np.testing.assert_allclose(
                actual[block], expected[block], rtol=2e-6, atol=2e-6
            )


@pytest.mark.parametrize("nlgeom", [False, "TL", "UL"])
def test_the_option_only_changes_the_capacity_matrix(nlgeom):
    """Lumped minus consistent: a symmetric thermal block with zero row sums."""
    systems = {}
    for lumped in (None, False, True):
        pb, assembly = _problem(_mesh("2Dplane"), nlgeom, lumped)
        _, thermal, matrix = _system(pb, assembly)
        systems[lumped] = matrix.toarray(), pb.get_D().copy()
    # default and explicit False: the same system, bit for bit
    assert np.array_equal(systems[None][0], systems[False][0])
    assert np.array_equal(systems[None][1], systems[False][1])
    change = systems[True][0] - systems[False][0]
    mechanical = np.setdiff1d(np.arange(change.shape[0]), thermal)
    scale = np.abs(systems[False][0]).max()
    assert np.abs(change[mechanical]).max() < 1e-12 * scale
    assert np.abs(change[:, mechanical]).max() < 1e-12 * scale
    block = change[np.ix_(thermal, thermal)]
    assert np.abs(block).max() > 1e-3
    np.testing.assert_allclose(block, block.T, atol=1e-12 * scale)
    np.testing.assert_allclose(block.sum(axis=1), 0, atol=1e-12 * scale)


def _shock(nlgeom, lumped, fourier, jump=100.0, elm_type="quad4", n=10, n_steps=10):
    """Undershoot below 300 K, per unit jump, after a step on the end X = 0."""
    fd.Assembly.delete_memory()
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(nx=n + 1, ny=2, y_max=1.0 / n, elm_type=elm_type)
    pb, _ = _problem(mesh, nlgeom, lumped, alpha=1e-5)
    dt = fourier * RHO * CAPACITY * (1.0 / n) ** 2 / CONDUCTIVITY
    pb.bc.add("Dirichlet", mesh.find_nodes("X", 0.0), "DispX", 0)
    pb.bc.add("Dirichlet", mesh.find_nodes("Y", 0.0), "DispY", 0)
    pb.bc.add(
        "Dirichlet",
        mesh.find_nodes("X", 0.0),
        "Temp",
        300.0 + jump,
        start_value=300.0,
        time_func=lambda t: 1.0 if t > 0 else 0.0,
    )
    pb.set_nr_criterion(
        "Fields",
        fields={
            "Disp": {"atol": 1e-9, "rtol": 1e-9},
            "Temp": {"atol": 1e-9, "rtol": 1e-9},
        },
    )
    lowest = []
    pb.nlsolve(
        dt=dt,
        tmax=n_steps * dt,
        update_dt=False,
        print_info=0,
        callback=lambda problem: lowest.append(problem.get_temp().min()),
        exec_callback_at_each_iter=True,
    )
    return max(0.0, 300.0 - min(lowest)) / jump


@pytest.mark.parametrize("nlgeom", [False, "TL", "UL"])
@pytest.mark.parametrize("fourier", [0.001, 0.01, 0.1, 1.0])
def test_lumped_capacity_has_no_undershoot_under_a_thermal_shock(nlgeom, fourier):
    assert _shock(nlgeom, True, fourier, jump=1.0) < 1e-8


@pytest.mark.parametrize("nlgeom", [False, "TL", "UL"])
def test_large_jump_does_not_undershoot_with_a_lumped_capacity(nlgeom):
    """A 100 K jump: no undershoot, against 27 % without lumping.

    Simcoon stores exactly ``rho c_p dT``, so the lumping is complete.
    """
    assert _shock(nlgeom, True, 0.001, jump=100.0) < 1e-8
    assert _shock(nlgeom, None, 0.001, jump=100.0) > 0.2


@pytest.mark.parametrize("nlgeom", [False, "TL"])
def test_consistent_capacity_undershoots_below_the_fourier_bound(nlgeom):
    assert _shock(nlgeom, None, 0.01, jump=1.0) > 0.1
    assert _shock(nlgeom, None, 1.0, jump=1.0) < 1e-8


def _uniform_response(nlgeom, lumped, loading):
    """Temperature and stress of a uniform adiabatic stretch or free heating."""
    mesh = _mesh("3D")
    pb, assembly = _problem(mesh, nlgeom, lumped)
    for axis in "XYZ":
        pb.bc.add("Dirichlet", mesh.find_nodes(axis, 0), "Disp" + axis, 0)
    if loading == "adiabatic":
        pb.bc.add("Dirichlet", mesh.find_nodes("X", 1), "DispX", 0.02)
    else:
        nodes = np.arange(mesh.n_nodes)
        pb.bc.add("Dirichlet", nodes, "Temp", 320.0, start_value=300.0)
    pb.set_nr_criterion(
        "Fields",
        fields={
            "Disp": {"atol": 1e-10, "rtol": 1e-10},
            "Temp": {"atol": 1e-10, "rtol": 1e-10},
        },
    )
    pb.nlsolve(dt=0.25, tmax=1.0, update_dt=False, print_info=0)
    return pb.get_temp().copy(), pb.get_disp().copy()


@pytest.mark.parametrize("nlgeom", [False, "TL", "UL"])
@pytest.mark.parametrize("loading", ["adiabatic", "free expansion"])
def test_uniform_fields_do_not_see_the_lumping(nlgeom, loading):
    """M_L and M_C act alike on a uniform temperature increment."""
    consistent = _uniform_response(nlgeom, None, loading)
    lumped = _uniform_response(nlgeom, True, loading)
    np.testing.assert_allclose(lumped[0], consistent[0], rtol=0, atol=1e-8)
    np.testing.assert_allclose(lumped[1], consistent[1], rtol=0, atol=1e-10)
    if loading == "adiabatic":
        assert consistent[0].max() < 300.0 - 1e-3  # stretching cools the block
        assert np.ptp(consistent[0]) < 1e-8


def test_quadratic_serendipity_elements_keep_the_consistent_capacity():
    """quad8 corner row sums are negative: the option falls back, with a warning."""
    pb, assembly = _problem(_mesh("2Dplane", "quad8"), False, True)
    with pytest.warns(UserWarning, match="Row-sum lumping"):
        _, _, lumped = _system(pb, assembly)
    pb, assembly = _problem(_mesh("2Dplane", "quad8"), False, None)
    _, _, consistent = _system(pb, assembly)
    np.testing.assert_allclose(
        lumped.toarray(), consistent.toarray(), rtol=1e-12, atol=1e-12
    )
