"""Start warnings of a simcoon law reach the user through the initialization call (start=True):
fedoo holds no knowledge of the law. Checked on a unified SMA law with C_M < C_A, which simcoon
warns about once per material with the Mises stress beyond which it stops the computation."""

import warnings

import numpy as np
import pytest
import simcoon as sim

import fedoo as fd

pytestmark = pytest.mark.skipif(
    not hasattr(sim, "umat_start_warnings"),
    reason="simcoon without umat_start_warnings",
)


def smadi(C_A, C_M):
    return np.array(
        [
            0,
            70000.0,
            70000.0,
            0.3,
            0.3,
            1e-6,
            1e-6,
            0.0,
            0.05,
            0.021,
            0.0,
            C_A,
            C_M,
            220.65,
            200.65,
            240.65,
            260.65,
            0.3,
            0.3,
            0.3,
            0.3,
            400.0,
            0.0,
            2.0,
            1e-6,
            1e-3,
            1.0,
            1e8,
        ]
    )


def _initialize(tag, props):
    space = fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=2, ny=2, nz=2, name="m_sma_" + tag)
    law = fd.constitutivelaw.Simcoon("SMADI", props, name="law_sma_" + tag)
    wf = fd.weakform.StressEquilibrium(law, space=space, name="wf_sma_" + tag)
    assembly = fd.Assembly.create(wf, mesh, name="asm_sma_" + tag)
    pb = fd.problem.NonLinear(assembly, name="pb_sma_" + tag)
    assembly.sv["Temp"] = np.full(assembly.n_gauss_points, 290.0)
    assembly.initialize(pb)
    return assembly


def test_one_warning_for_the_whole_mesh():
    props = smadi(6.0, 5.0)
    (message,) = sim.umat_start_warnings("SMADI", props)
    with pytest.warns(RuntimeWarning, match="C_M < C_A") as record:
        assembly = _initialize("cross", props)
    assert assembly.n_gauss_points > 1
    assert len(record) == 1
    assert str(record[0].message) == message


def test_no_warning_when_the_lines_do_not_cross():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _initialize("ok", smadi(5.0, 6.0))
