from types import SimpleNamespace

import numpy as np
import pytest
from simcoon import Rotation

import fedoo as fd
from fedoo.core.mechanical3d import MechanicalUMAT
from fedoo.util.voigt_tensors import StrainTensorList, StressTensorList


def _assembly(n_points=1, nlgeom=False):
    return SimpleNamespace(
        mesh=fd.mesh.rectangle_mesh(2, 2, elm_type="quad4", ndim=3),
        n_elm_gp=n_points,
        n_gauss_points=n_points,
        _nlgeom=nlgeom,
        space=SimpleNamespace(get_dimension=lambda: "3D", list_variables=lambda: []),
        sv={},
        sv_component={},
    )


@pytest.mark.parametrize(
    ("initial_stretch", "use_elastic_tangent"), [(1.0, True), (1.1, True), (1.1, False)]
)
def test_ul_safe_umat_tangent_uses_the_committed_configuration(
    initial_stretch, use_elastic_tangent, monkeypatch
):
    calls = []
    reference = np.diag([20.0, 30.0, 40.0, 5.0, 6.0, 7.0])

    def umat(*args, start, **kwargs):
        calls.append(start)
        return args[4], args[7], args[10], reference.copy()

    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(3, 2, elm_type="quad4")
    material = MechanicalUMAT(
        umat, is_isotropic=True, use_elastic_tangent=use_elastic_tangent
    )
    weakform = fd.weakform.StressEquilibrium(material, nlgeom="UL")
    assembly = fd.Assembly.create(weakform, mesh)
    problem = fd.problem.NonLinear(assembly)
    stretch = 1.4
    F0 = np.diag([initial_stretch, 1.0, 1.0])
    assembly.sv["F"] = np.repeat(F0[:, :, None], assembly.n_gauss_points, axis=2)
    problem.set_dof("DispX", (stretch - 1) * mesh.nodes[:, 0])
    problem.initialize()
    np.testing.assert_allclose(
        assembly.sv["TangentMatrix"][0, 0], reference[0, 0] / initial_stretch
    )
    assert "ElasticMatrix" not in assembly.sv
    if not use_elastic_tangent:
        assert "_ReferenceElasticMatrix" not in assembly.sv
        return
    cached_reference = assembly.sv["_ReferenceElasticMatrix"]
    if initial_stretch == 1:
        assert cached_reference is assembly.sv["TangentMatrix"]
    problem.update()

    newton_tangent = assembly.sv["TangentMatrix"]
    problem.set_start()
    assert assembly.sv["TangentMatrix"] is newton_tangent
    assert assembly.sv_start["TangentMatrix"] is newton_tangent

    current = assembly.current
    newton_matrix = current.get_global_matrix()
    assemble = current.assemble_global_mat
    expected = stretch**3 / initial_stretch**4 * reference[0, 0]

    def check_safe_tangent(compute):
        assert compute == "matrix"
        # Pull back the initial Kirchhoff tangent, then push it forward to Cauchy.
        np.testing.assert_allclose(current.sv["TangentMatrix"][0, 0], expected)
        assemble(compute)

    monkeypatch.setattr(current, "assemble_global_mat", check_safe_tangent)
    safe_matrix = problem._elastic_reference_matrix()

    assert current.sv["TangentMatrix"] is newton_tangent
    assert current.get_global_matrix() is newton_matrix
    assert (safe_matrix - newton_matrix).nnz
    assert calls == [True, False]
    np.testing.assert_allclose(
        assembly.current.mesh.nodes[:, 0], stretch * mesh.nodes[:, 0]
    )
    assert assembly.sv["_ReferenceElasticMatrix"] is cached_reference

    def check_forced_prediction(keep_tangent):
        assert keep_tangent
        np.testing.assert_allclose(problem.get_A().toarray(), safe_matrix.toarray())
        assert current.get_global_matrix() is newton_matrix

    monkeypatch.setattr(problem, "elastic_prediction", check_forced_prediction)
    problem.force_elastic_matrix_next_iter()
    problem.solve_time_increment(max_subiter=1)

    def fail_after_assembly(compute):
        check_safe_tangent(compute)
        raise RuntimeError("assembly failed")

    monkeypatch.setattr(current, "assemble_global_mat", fail_after_assembly)
    with pytest.raises(RuntimeError, match="assembly failed"):
        problem._elastic_reference_matrix()
    assert current.sv["TangentMatrix"] is newton_tangent
    assert current.get_global_matrix() is newton_matrix


@pytest.mark.parametrize("nlgeom", ["TL", "UL"])
def test_hyperelastic_safe_tangent_is_evaluated_at_the_committed_deformation(nlgeom):
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(3, 2, elm_type="quad4")
    material = fd.constitutivelaw.Simcoon("NEOHC", [100.0, 500.0])
    assembly = fd.Assembly.create(fd.weakform.StressEquilibrium(material), mesh)
    problem = fd.problem.NonLinear(assembly, nlgeom=nlgeom)
    problem.set_dof("DispX", 0.35 * mesh.nodes[:, 0])
    problem.initialize()
    problem.update()
    problem.set_start()

    state = assembly.sv.copy()
    original_values = {key: state[key].copy() for key in ("Statev", "Wm", "F")}
    current = assembly.current
    matrix = current.get_global_matrix()
    safe_tangent = material.get_elastic_tangent(assembly, problem)
    safe = problem._elastic_reference_matrix()

    np.testing.assert_allclose(
        safe_tangent, state["TangentMatrix"], rtol=1e-10, atol=1e-10
    )
    assert not np.allclose(
        safe_tangent, MechanicalUMAT.get_elastic_tangent(material, assembly, problem)
    )
    np.testing.assert_allclose(safe.toarray(), matrix.toarray(), rtol=1e-10, atol=1e-10)
    assert current.get_global_matrix() is matrix
    assert assembly.sv["TangentMatrix"] is state["TangentMatrix"]
    for key, values in original_values.items():
        np.testing.assert_array_equal(assembly.sv[key], values)


def test_ul_safe_tangent_follows_an_orthotropic_material_frame():
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=2, ny=2, nz=2, elm_type="hex8")
    props = [150000, 10000, 10000, 0.3, 0.3, 0.45, 5000, 5000, 3500, 0, 0, 0]
    material = fd.constitutivelaw.Simcoon("ELORT", props)
    material.local_frame = Rotation.from_euler(
        "xyz", [0, 20, 10], degrees=True
    ).as_matrix()
    weakform = fd.weakform.StressEquilibrium(material, nlgeom="UL")
    assembly = fd.Assembly.create(weakform, mesh)
    problem = fd.problem.NonLinear(assembly)
    spin = Rotation.from_euler("xyz", [0, 0, 35], degrees=True)
    displacement = mesh.nodes @ (spin.as_matrix() - np.eye(3)).T
    for axis, values in zip("XYZ", displacement.T):
        problem.set_dof("Disp" + axis, values)
    problem.initialize()
    initial_tangent = material.get_elastic_tangent(assembly, problem)[:, :, 0]
    problem.update()
    problem.set_start()

    committed_frame = assembly.sv["_MaterialFrame"].copy()
    tangent = material.get_elastic_tangent(assembly, problem)

    assert not np.allclose(tangent[:, :, 0], initial_tangent)
    np.testing.assert_allclose(
        tangent[:, :, 0], spin.apply_stiffness(initial_tangent), atol=1e-8
    )
    np.testing.assert_array_equal(assembly.sv["_MaterialFrame"], committed_frame)


def test_generic_mechanical_umat_callback_and_metadata():
    calls = []
    tangent = np.diag([2.0, 3.0, 4.0, 5.0, 6.0, 7.0])[:, :, None]

    def umat(
        strain,
        dstrain,
        F0,
        F1,
        stress,
        DR,
        props,
        statev_start,
        time,
        dtime,
        wm_start,
        temperature,
        *,
        ndi,
        tangent_mode,
        start,
        corate,
    ):
        calls.append(
            {
                "strain": np.asarray(strain),
                "dstrain": np.asarray(dstrain),
                "props": props,
                "time": time,
                "dtime": dtime,
                "ndi": ndi,
                "tangent_mode": tangent_mode,
                "start": start,
                "corate": corate,
            }
        )
        statev = statev_start.copy()
        if not start:
            statev[0] += 1.0
        wm = wm_start.copy()
        wm[0] += 2.0
        return stress + dstrain, statev, wm, tangent

    material = MechanicalUMAT(
        umat,
        [10.0, 20.0],
        n_statev=2,
        props_label={"first": 0, "second": 1},
        statev_label={"internal": 0},
        tangent_mode=2,
    )
    assembly = _assembly()
    problem = SimpleNamespace(time=1.5, dtime=0.25)

    material.initialize(assembly, problem)

    assert material.props_label == {"first": 0, "second": 1}
    assert material.statev_label == {"internal": 0}
    assert assembly.sv_component["internal"] == ("Statev", 0)
    assert assembly.sv["Statev"].shape == (2, 1)
    assert calls[0]["time"] == 0
    assert calls[0]["dtime"] == 0
    assert calls[0]["ndi"] == 3
    assert calls[0]["tangent_mode"] == 2
    assert calls[0]["start"] is True
    assert calls[0]["corate"] == "log_r"
    np.testing.assert_allclose(calls[0]["props"], [[10.0], [20.0]])

    strain_start = StrainTensorList(np.zeros((6, 1)))
    stress_start = StressTensorList(np.zeros((6, 1)))
    dstrain = StrainTensorList(np.arange(1.0, 7.0)[:, None] * 1e-3)
    assembly.sv.update(
        Strain=strain_start,
        Stress=stress_start,
        DStrain=dstrain,
    )
    assembly.sv_start = dict(assembly.sv)
    material.update(assembly, problem)

    assert calls[1]["time"] == 1.5
    assert calls[1]["dtime"] == 0.25
    assert calls[1]["start"] is False
    assert calls[1]["corate"] == "log_r"
    np.testing.assert_allclose(calls[1]["dstrain"], dstrain.asarray())
    np.testing.assert_allclose(assembly.sv["Stress"].asarray(), dstrain.asarray())
    np.testing.assert_allclose(assembly.sv["Statev"], [[1.0], [0.0]])
    np.testing.assert_allclose(assembly.sv["Wm"][0], 2.0)
    np.testing.assert_allclose(assembly.sv["TangentMatrix"], tangent)


def test_initial_statev_is_stored_on_the_assembly_and_broadcast_by_label():
    initial_calls = []

    def umat(
        strain,
        dstrain,
        F0,
        F1,
        stress,
        DR,
        props,
        statev_start,
        time,
        dtime,
        wm_start,
        temperature,
        *,
        ndi,
        tangent_mode,
        start,
        corate,
    ):
        initial_calls.append(statev_start.copy())
        return stress, statev_start.copy(), wm_start.copy(), np.eye(6)

    material = MechanicalUMAT(
        umat,
        n_statev=3,
        statev_label={"P": 0, "EP": slice(1, 3)},
    )
    assembly = _assembly(n_points=3)

    material.set_initial_statev(assembly, "P", [1.0, 2.0, 3.0])
    material.set_initial_statev(assembly, "EP", [4.0, 5.0])

    expected = np.array(
        [
            [1.0, 2.0, 3.0],
            [4.0, 4.0, 4.0],
            [5.0, 5.0, 5.0],
        ]
    )
    np.testing.assert_allclose(assembly.sv["Statev"], expected)

    material.initialize(assembly, SimpleNamespace())
    np.testing.assert_allclose(assembly.sv["Statev"], expected)
    np.testing.assert_allclose(initial_calls[0], expected)
    with np.testing.assert_raises_regex(RuntimeError, "before assembly initialization"):
        material.set_initial_statev(assembly, "P", 0.0)

    second_assembly = _assembly(n_points=2)
    material.set_initial_statev(second_assembly, "P", 9.0)
    material.initialize(second_assembly, SimpleNamespace())
    np.testing.assert_allclose(second_assembly.sv["Statev"][0], [9.0, 9.0])
    np.testing.assert_allclose(second_assembly.sv["Statev"][1:], 0.0)
    np.testing.assert_allclose(initial_calls[1], second_assembly.sv["Statev"])


def test_reset_discards_initial_statev_and_allows_reapplication():
    class InitializingUMAT(MechanicalUMAT):
        def _call_umat(self, *args, **kwargs):
            assert kwargs["start"] is True
            statev = args[7].copy()
            statev[0] = args[11]
            return args[4], statev, args[10].copy(), np.eye(6)

    space = fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=2, ny=2, nz=2)
    material = InitializingUMAT(n_statev=1, statev_label={"T": 0})
    assembly = fd.Assembly.create(
        fd.weakform.StressEquilibrium(material, space=space), mesh
    )
    problem = fd.problem.NonLinear(assembly)
    assembly.sv["Temp"] = np.full(assembly.n_gauss_points, 300.0)
    material.set_initial_statev(assembly, "T", 280.0)
    assembly.initialize(problem)
    np.testing.assert_array_equal(assembly.sv["Statev"][0], 280.0)

    assembly.reset()
    assembly.sv["Temp"] = np.full(assembly.n_gauss_points, 350.0)
    assembly.initialize(problem)
    np.testing.assert_array_equal(assembly.sv["Statev"][0], 350.0)

    assembly.reset()
    assembly.sv["Temp"] = np.full(assembly.n_gauss_points, 350.0)
    material.set_initial_statev(assembly, "T", 290.0)
    assembly.initialize(problem)
    np.testing.assert_array_equal(assembly.sv["Statev"][0], 290.0)


def test_shared_material_keeps_nested_call_options_local(monkeypatch):
    import simcoon

    material = fd.constitutivelaw.Simcoon("ELISO", [70000.0, 0.3, 0.0])
    outer = _assembly(nlgeom="UL")
    outer.weakform = SimpleNamespace(
        corate="jaumann", convert_tangent=True, _tangent_output="spatial"
    )
    inner = _assembly()
    problem = SimpleNamespace(time=0.0, dtime=0.1)
    calls = []

    def umat(name, *args, **kwargs):
        calls.append(kwargs.copy())
        if not kwargs["start"] and kwargs["tangent_output"] == "spatial":
            material.update(inner, problem)
        return args[4], args[7].copy(), args[10].copy(), np.eye(6)

    monkeypatch.setattr(simcoon, "umat", umat)
    outer.sv["F"] = np.eye(3)[:, :, None]
    for assembly in (outer, inner):
        material.initialize(assembly, problem)
        assembly.sv["Strain"] = StrainTensorList(np.zeros((6, 1)))
        assembly.sv["Stress"] = StressTensorList(np.zeros((6, 1)))
        assembly.sv_start = dict(assembly.sv)
    material.update(outer, problem)

    assert [call["start"] for call in calls] == [True, True, False, False]
    assert [call["corate"] for call in calls] == [0, 3, 0, 3]
    assert [call.get("tangent_output", "box") for call in calls] == [
        "box",
        "box",
        "spatial",
        "box",
    ]
    assert outer._tangent_converted
    assert not inner._tangent_converted
    assert not {
        "_start",
        "_start_passed",
        "_corate",
        "_in_material_frame",
        "_tangent_output",
        "_tangent_converted",
    }.intersection(vars(material))


def test_initialize_preserves_a_valid_manual_statev_array():
    seen = []

    def umat(*args, **kwargs):
        seen.append(args[7].copy())
        return args[4], args[7].copy(), args[10].copy(), np.eye(6)

    material = MechanicalUMAT(umat, n_statev=2)
    assembly = _assembly(n_points=3)
    initial = np.arange(6.0).reshape(2, 3)
    assembly.sv["Statev"] = initial.copy()

    material.initialize(assembly, SimpleNamespace())

    np.testing.assert_allclose(assembly.sv["Statev"], initial)
    np.testing.assert_allclose(seen[0], initial)


def test_initialize_consumes_weakform_deformation_gradient_without_overwriting_it():
    seen = []

    def umat(*args, **kwargs):
        seen.append((args[2].copy(), args[3].copy()))
        return args[4], args[7].copy(), args[10].copy(), np.eye(6)

    material = MechanicalUMAT(umat)
    assembly = _assembly(n_points=2, nlgeom="UL")
    deformation_gradient = np.repeat(np.eye(3)[:, :, None], 2, axis=2)
    deformation_gradient[0, 0] = [1.1, 1.2]
    assembly.sv["F"] = deformation_gradient

    material.initialize(assembly, SimpleNamespace())

    assert assembly.sv["F"] is deformation_gradient
    np.testing.assert_allclose(seen[0][0], deformation_gradient)
    np.testing.assert_allclose(seen[0][1], deformation_gradient)


def test_initialize_rejects_an_invalid_manual_statev_shape():
    material = MechanicalUMAT(lambda *args, **kwargs: None, n_statev=2)
    assembly = _assembly(n_points=3)
    assembly.sv["Statev"] = np.zeros((2, 1))

    with np.testing.assert_raises_regex(ValueError, "expected \\(2, 3\\)"):
        material.initialize(assembly, SimpleNamespace())


def test_corate_on_law_deprecated():
    # The objective rate belongs to the weak form; setting it on a law is
    # ignored, and is deprecated before becoming an error.
    material = fd.constitutivelaw.Simcoon(
        "ELISO", np.array([210000.0, 0.3, 0.0]), name="corate_law"
    )
    with pytest.warns(DeprecationWarning, match="wf.corate"):
        material.corate = "log"
    with pytest.warns(DeprecationWarning, match="ignored"):
        assert material.corate == "log"
    assert not hasattr(fd.constitutivelaw.ElasticIsotrop(1.0, 0.3), "corate")
