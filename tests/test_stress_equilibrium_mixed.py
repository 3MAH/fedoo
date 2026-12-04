"""Regression test for StressEquilibriumMixed in the nearly-incompressible limit.

Guards the bulk-modulus scaling of the pressure-constraint equation. The mixed
(u, Pressure) formulation scales the constraint by 1/K_scale while the momentum
coupling is unscaled, so the assembled tangent is symmetric AND consistent with
the residual (under the inherited assume_sym=True) only when K_scale equals the
true bulk modulus K. When ``bulk_modulus`` is left to its default (None), K_scale
must be read from the tangent as (1/9) sum_{i,j<3} H[i][j] = K (NOT trH/9, which
is off by ~2-3x and made Newton diverge to a wrong solution).

Test: uniaxial-stress compression of a nearly-incompressible block (nu = 0.499),
solved with the DEFAULT bulk_modulus=None. It must converge and reproduce the
incompressible Poisson response (lateral expansion = nu * axial strain), and
match the reference run with bulk_modulus = K.
"""

import numpy as np
import pytest

import fedoo as fd


def _solve_compression(bulk_modulus, E=1.0e3, nu=0.499, dz=-1.0e-2):
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(
        nx=4,
        ny=4,
        nz=4,
        x_min=0,
        x_max=1,
        y_min=0,
        y_max=1,
        z_min=0,
        z_max=1,
        elm_type="hex8",
        name="Cube",
    )
    mat = fd.constitutivelaw.ElasticIsotrop(E, nu, name="M")
    wf = fd.weakform.StressEquilibriumMixed(
        mat, bulk_modulus=bulk_modulus, nlgeom=False, name="W"
    )
    fd.Assembly.create(wf, mesh, name="A")
    pb = fd.problem.NonLinear("A")
    pb.set_nr_criterion("Displacement", tol=1e-6, max_subiter=40)

    # quarter symmetry + imposed top compression, lateral faces free (uniaxial stress)
    pb.bc.add("Dirichlet", mesh.find_nodes("X", 0.0), "DispX", 0.0)
    pb.bc.add("Dirichlet", mesh.find_nodes("Y", 0.0), "DispY", 0.0)
    pb.bc.add("Dirichlet", mesh.find_nodes("Z", 0.0), "DispZ", 0.0)
    pb.bc.add(
        "Dirichlet",
        mesh.find_nodes("Z", 1.0),
        "DispZ",
        dz,
        time_func=lambda tf: min(1.0, tf * 1e9),  # step load
    )
    pb.initialize()
    pb.tmax = 1.0
    pb.dtime = 1.0
    pb.set_start()
    pb.time = 0.0
    convergence, nb_iter, res = pb.solve_time_increment()
    return pb, mesh, convergence, nb_iter, res


def test_mixed_nearly_incompressible_default_bulk():
    """Default bulk_modulus=None must converge and give the incompressible response."""
    E, nu, dz = 1.0e3, 0.499, -1.0e-2

    pb, mesh, conv, nb_iter, res = _solve_compression(None, E=E, nu=nu, dz=dz)

    # 1. Must converge (the trH/9 scaling made this diverge: conv=0).
    assert conv, f"mixed (bulk=None) did not converge: res={res:g}, nb_iter={nb_iter}"
    # linear problem with a consistent tangent -> very few iterations
    assert nb_iter <= 4, f"too many NR iterations ({nb_iter}): tangent inconsistent?"

    # 2. Incompressible Poisson response: lateral expansion = nu * |axial strain|.
    #    Uniaxial stress, axial strain = dz / height = -1e-2 over a unit cube.
    dispx = pb.get_dof_solution("DispX")
    lateral_expected = nu * abs(dz)  # DispX at x=1
    assert np.isclose(np.max(np.abs(dispx)), lateral_expected, rtol=0.03), (
        f"lateral expansion {np.max(np.abs(dispx)):g} != incompressible "
        f"{lateral_expected:g} (would lock or be wrong without the K_scale fix)"
    )


def test_mixed_bulk_none_matches_explicit_bulk():
    """bulk_modulus=None must give the same solution as bulk_modulus=K."""
    E, nu = 1.0e3, 0.499
    K = E / (3 * (1 - 2 * nu))

    pb_none, _, conv_none, _, _ = _solve_compression(None, E=E, nu=nu)
    pb_K, _, conv_K, _, _ = _solve_compression(K, E=E, nu=nu)

    assert conv_none and conv_K
    sol_none = pb_none.get_dof_solution()
    sol_K = pb_K.get_dof_solution()
    diff = np.max(np.abs(sol_none - sol_K))
    scale = np.max(np.abs(sol_K))
    assert (
        diff < 1e-3 * scale
    ), f"bulk=None and bulk=K solutions differ by {diff:g} (scale {scale:g})"


# Finite strain: tau = dev(tau_bar) - P 1 with P = -K ln(J), per reference volume.
E_FS, NU_FS = 1.0e3, 0.3
K_FS = E_FS / (3 * (1 - 2 * NU_FS))
MU_FS = E_FS / (2 * (1 + NU_FS))


def _finite_strain_law(law):
    if law == "isotropic":
        return fd.constitutivelaw.ElasticIsotrop(E_FS, NU_FS)
    if law == "anisotropic":  # its stress on an isochoric strain has a trace
        rng = np.random.default_rng(27)
        A = rng.normal(size=(6, 6))
        return fd.constitutivelaw.ElasticAnisotropic(40 * (A @ A.T + 6 * np.eye(6)))
    return fd.constitutivelaw.Simcoon("NEOHC", np.array([MU_FS, K_FS]))


def _trial_system(nlgeom, law):
    """Assembled system at a sheared trial state that violates the constraint."""
    fd.Assembly.delete_memory()
    space = fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=2, ny=2, nz=3, z_max=2.0, elm_type="hex8")
    wf = fd.weakform.StressEquilibriumMixed(
        _finite_strain_law(law), bulk_modulus=K_FS, nlgeom=nlgeom
    )
    if law == "anisotropic":  # its tangent is not symmetric, TL assumes it is
        wf.assembly_options["assume_sym"] = False
    assembly = fd.Assembly.create(wf, mesh)
    pb = fd.problem.NonLinear(assembly)
    pb.initialize()
    pb.dtime = 0.2
    pb.set_start()
    rng = np.random.default_rng(17)
    n, trial = mesh.n_nodes, np.zeros(pb.n_dof)
    gradient = np.array([[0.08, 0.05, 0.02], [0.03, -0.05, 0.01], [0.01, 0.04, -0.1]])
    blocks = {}
    for i, axis in enumerate("XYZ"):
        rank = space.variable_rank("Disp" + axis)
        trial[rank * n : (rank + 1) * n] = (gradient @ mesh.nodes.T)[i]
        trial[rank * n : (rank + 1) * n] += 2e-3 * rng.normal(size=n)
        blocks.setdefault("Disp", []).extend(range(rank * n, (rank + 1) * n))
    rank = space.variable_rank("Pressure")
    trial[rank * n : (rank + 1) * n] = 0.02 * K_FS * (1 + mesh.nodes[:, 2])
    blocks["Pressure"] = list(range(rank * n, (rank + 1) * n))
    pb._dU = trial.copy()
    pb.update()
    return pb, assembly, trial, {k: np.array(v) for k, v in blocks.items()}


@pytest.mark.parametrize("law", ["isotropic", "anisotropic", "NEOHC"])
def test_finite_strain_tl_and_ul_assemble_the_same_system(law):
    systems = []
    for nlgeom in ("TL", "UL"):
        pb, assembly, _, _ = _trial_system(nlgeom, law)
        matrix = assembly.current.get_global_matrix().toarray()
        systems.append((matrix, pb.get_D().copy()))
    for total, updated in zip(*systems):
        np.testing.assert_allclose(
            total, updated, rtol=0, atol=1e-10 * abs(updated).max()
        )


@pytest.mark.parametrize("nlgeom", ["TL", "UL"])
@pytest.mark.parametrize("law", ["isotropic", "anisotropic", "NEOHC"])
def test_finite_strain_tangent_matches_residual_derivatives(nlgeom, law):
    pb, assembly, trial, blocks = _trial_system(nlgeom, law)
    tangent = assembly.current.get_global_matrix().copy()
    rng = np.random.default_rng(13)
    for name, scale in (("Disp", 1.0), ("Pressure", K_FS)):
        direction = np.zeros(pb.n_dof)
        direction[blocks[name]] = scale * rng.normal(size=len(blocks[name]))
        h = 1e-6
        pb._dU = trial + h * direction
        pb.update(compute="vector")
        plus = -pb.get_D().copy()
        pb._dU = trial - h * direction
        pb.update(compute="vector")
        minus = -pb.get_D().copy()
        actual, expected = (plus - minus) / (2 * h), tangent @ direction
        for rows in blocks.values():
            np.testing.assert_allclose(
                actual[rows], expected[rows], rtol=0, atol=1e-6 * abs(expected).max()
            )


def test_finite_strain_total_lagrangian_matrix_is_symmetric():
    """The TL form keeps assume_sym: its saddle-point matrix must be symmetric."""
    _, assembly, _, _ = _trial_system("TL", "isotropic")
    matrix = assembly.current.get_global_matrix().toarray()
    assert abs(matrix - matrix.T).max() < 1e-10 * abs(matrix).max()


def _uniaxial_compression(nlgeom, stretch=0.8, nb_steps=4):
    fd.Assembly.delete_memory()
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=3, ny=3, nz=3, elm_type="hex8")
    wf = fd.weakform.StressEquilibriumMixed(
        _finite_strain_law("isotropic"), bulk_modulus=K_FS, nlgeom=nlgeom
    )
    assembly = fd.Assembly.create(wf, mesh)
    pb = fd.problem.NonLinear(assembly)
    pb.set_nr_criterion("Displacement", tol=1e-10, max_subiter=20)
    for axis in "XYZ":
        pb.bc.add("Dirichlet", mesh.find_nodes(axis, 0.0), "Disp" + axis, 0.0)
    top = mesh.find_nodes("Z", 1.0)
    pb.bc.add("Dirichlet", top, "DispZ", stretch - 1)
    pb.initialize()
    pb.tmax, pb.dtime = 1.0, 1.0 / nb_steps
    pb.set_start()
    iterations = []
    for step in range(nb_steps):
        pb.time = step * pb.dtime
        convergence, nb_iter, _ = pb.solve_time_increment()
        assert convergence
        iterations.append(nb_iter)
        pb.set_start()
    return pb, assembly, mesh, top, iterations


@pytest.mark.parametrize("nlgeom", ["TL", "UL"])
def test_finite_strain_uniaxial_compression_is_the_hencky_solution(nlgeom):
    """With a finite K the mixed form is the Hencky law: tau_zz = E ln(lambda)."""
    stretch = 0.8
    pb, assembly, mesh, top, iterations = _uniaxial_compression(nlgeom, stretch)
    lateral = stretch ** (-NU_FS)
    volume = stretch * lateral**2
    np.testing.assert_allclose(
        pb.get_dof_solution("DispX")[mesh.find_nodes("X", 1.0)], lateral - 1, rtol=1e-8
    )
    force = pb.get_ext_forces("DispZ")[top].sum()
    np.testing.assert_allclose(force, E_FS * np.log(stretch) / stretch, rtol=1e-8)
    stress = np.asarray(assembly.sv["Stress"])  # Cauchy
    np.testing.assert_allclose(stress[2], E_FS * np.log(stretch) / volume, rtol=1e-8)
    np.testing.assert_allclose(stress[:2], 0, atol=1e-8 * E_FS)
    np.testing.assert_allclose(  # Kirchhoff pressure
        pb.get_dof_solution("Pressure"), -K_FS * np.log(volume), rtol=1e-8
    )
    assert max(iterations) <= 5


@pytest.mark.parametrize("nlgeom", ["TL", "UL"])
def test_finite_strain_rollback_keeps_the_committed_state(nlgeom):
    """A discarded trial must leave the total stress and strain of the start."""
    pb, assembly, _, _, _ = _uniaxial_compression(nlgeom, 0.9, nb_steps=1)
    keys = ("Stress", "Strain", "StressDev", "StrainIsochoric")
    committed = {k: np.array(assembly.sv[k].asarray()) for k in keys}
    rng = np.random.default_rng(3)
    pb._dU = 1e-2 * rng.normal(size=pb.n_dof)
    pb.update()
    assert not np.allclose(assembly.sv["Stress"].asarray(), committed["Stress"])
    pb.to_start()
    for source in (assembly.sv, assembly.sv_start):
        for key in keys:
            np.testing.assert_allclose(source[key].asarray(), committed[key])


if __name__ == "__main__":
    import pytest

    pytest.main([__file__])
