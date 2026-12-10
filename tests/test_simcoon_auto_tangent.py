"""Automatic material tangent of the Simcoon laws (``tangent_mode="auto"``).

Each increment starts with the continuum tangent (robust on a large step) and the
solver switches the law to the algorithmic one once the residual has dropped, so
that the end of the increment converges quadratically. A retried increment starts
with the algorithmic tangent.
"""

from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest

import fedoo as fd

pytest.importorskip("simcoon")

EPICP = np.array([200e3, 0.3, 1e-5, 300.0, 1000.0, 0.5])  # yields at 0.15 % strain


def _stretch(tag, tangent_mode=None, strain=0.01, shear=0.0, **nr):
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(2, 2, 2, 0, 1, 0, 1, 0, 1, "hex8", name="m_auto_" + tag)
    law = fd.constitutivelaw.Simcoon(
        "EPICP", EPICP, tangent_mode=tangent_mode, name="law_auto_" + tag
    )
    modes = []
    call_umat = law._call_umat

    def spy(*args, **kwargs):
        if not kwargs["start"]:  # the initialization call is not an iteration
            modes.append(kwargs["tangent_mode"])
        return call_umat(*args, **kwargs)

    law._call_umat = spy
    wf = fd.weakform.StressEquilibrium(law, name="wf_auto_" + tag)
    assembly = fd.Assembly.create(wf, mesh, name="asm_auto_" + tag)
    pb = fd.problem.NonLinear(assembly, name="pb_auto_" + tag)
    left, right = mesh.find_nodes("X", 0.0), mesh.find_nodes("X", 1.0)
    if shear:  # clamped box, stretched and sheared: non-proportional flow
        pb.bc.add("Dirichlet", left, "Disp", 0.0)
        pb.bc.add("Dirichlet", right, "DispY", shear)
    else:  # uniaxial stretch
        pb.bc.add("Dirichlet", left, "DispX", 0.0)
        pb.bc.add("Dirichlet", mesh.find_nodes("Y", 0.0), "DispY", 0.0)
        pb.bc.add("Dirichlet", mesh.find_nodes("Z", 0.0), "DispZ", 0.0)
    pb.bc.add("Dirichlet", right, "DispX", strain)
    if nr:
        pb.set_nr_criterion("Force", **nr)
    return pb, assembly, modes


def test_auto_resolves_from_the_assembly_state():
    law = fd.constitutivelaw.Simcoon("EPICP", EPICP, name="law_auto_resolve")
    assert law.tangent_mode == "auto" and law.supports_automatic_tangent
    assert law._tangent_mode_for(SimpleNamespace()) == 1
    assert (
        law._tangent_mode_for(SimpleNamespace(_automatic_consistent_tangent=True)) == 2
    )
    law.tangent_mode = 2
    assert not law.supports_automatic_tangent
    assert (
        law._tangent_mode_for(SimpleNamespace(_automatic_consistent_tangent=False)) == 2
    )


def test_auto_starts_continuum_and_switches_within_the_increment():
    pb, assembly, modes = _stretch("switch", tol=1e-8)
    pb.nlsolve(dt=0.25, tmax=1.0, update_dt=False, print_info=0)
    # every increment begins with the continuum tangent and ends algorithmic
    assert modes[0] == 1
    assert 2 in modes
    switches_back = sum(1 for pair in pairwise(modes) if pair == (2, 1))
    assert switches_back >= 2  # the next increments start continuum again
    assert np.asarray(assembly.sv["Statev"])[1].min() > 0  # plastic everywhere


def test_auto_lands_on_the_algorithmic_solution():
    pb_auto, asm_auto, _ = _stretch("same_auto")
    pb_auto.nlsolve(dt=0.25, tmax=1.0, update_dt=False, print_info=0)
    pb_alg, asm_alg, _ = _stretch("same_alg", tangent_mode=2)
    pb_alg.nlsolve(dt=0.25, tmax=1.0, update_dt=False, print_info=0)
    s_auto = np.asarray(asm_auto.sv["Stress"])
    s_alg = np.asarray(asm_alg.sv["Stress"])
    assert np.allclose(s_auto, s_alg, rtol=1e-2, atol=1e-2 * np.abs(s_alg).max())


def _count_solves(tag, tangent_mode, **kwargs):
    pb, _, _ = _stretch(
        tag, tangent_mode=tangent_mode, tol=1e-8, max_subiter=80, **kwargs
    )
    solves = [0]
    solve = pb.solve_nr_increment

    def counted(*args, **kw):
        solves[0] += 1
        return solve(*args, **kw)

    pb.solve_nr_increment = counted
    pb.nlsolve(dt=0.25, tmax=1.0, update_dt=False, print_info=0)
    return solves[0]


def test_auto_converges_as_fast_as_the_algorithmic_tangent():
    """Non-proportional flow: the continuum tangent converges linearly."""
    load = {"strain": 0.01, "shear": 0.01}
    auto = _count_solves("count_auto", None, **load)
    algorithmic = _count_solves("count_alg", 2, **load)
    continuum = _count_solves("count_cont", 1, **load)
    assert auto <= algorithmic + 1
    assert 3 * auto < continuum


def test_switch_ratio_zero_keeps_the_continuum_tangent_while_it_converges():
    pb, _, modes = _stretch("ratio0", tol=1e-8, auto_tangent_switch_ratio=0.0)
    pb.nlsolve(dt=0.25, tmax=1.0, update_dt=False, print_info=0)
    assert modes[0] == 1


def test_retried_increment_starts_algorithmic():
    pb, _, modes = _stretch("retry")
    pb._auto_tangent_retry = True  # as left by a failed increment
    pb.nlsolve(dt=0.25, tmax=0.25, update_dt=True, print_info=0)
    assert modes[0] == 2
    assert pb._auto_tangent_retry is False  # reset by the converged increment


@pytest.mark.parametrize("value", [-0.1, 1.0, True, "0.1"])
def test_switch_ratio_is_validated(value):
    pb, _, _ = _stretch("ratio_bad_" + str(value).replace(".", "_").replace("-", "m"))
    with pytest.raises(ValueError):
        pb.set_nr_criterion("Force", auto_tangent_switch_ratio=value)
