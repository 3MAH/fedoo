"""Check Newton control without a material, accelerator or assembled sparse matrix."""

from math import inf, nan

import pytest

from fedoo.core.newton import force_error, solve_equilibrium


def run(initial, correct, evaluate, **kwargs):
    return solve_equilibrium(
        initial,
        correct,
        evaluate,
        tolerance=1e-8,
        limit=kwargs.pop("limit", 5),
        **kwargs,
    )


def unexpected(*args):
    pytest.fail("Unexpected operator call")


def test_initial_balance_and_iteration_limit():
    initial = True, 0.0, 1.0
    assert run(initial, unexpected, unexpected, limit=0) == (True, 0, 0)
    assert run(initial, unexpected, unexpected, linearized=True, limit=0) == (
        False,
        0,
        0,
    )
    assert run(None, unexpected, unexpected, limit=0) == (False, 0, inf)


def test_linearized_zero_needs_nonlinear_update():
    calls = []

    def evaluate(step):
        calls.append(step)
        return True, 0.0, 1.0

    result = run(
        (True, 0.0, 4.0),
        lambda *args: calls.append(args),
        evaluate,
        work=unexpected,
        linearized=True,
    )
    assert calls == [(0, 0.0, 4.0), 1.0]
    assert result == (True, 1, 0.0)


def test_invalid_kinematics_backtrack_predictor_without_another_solve():
    steps = []

    def evaluate(step):
        steps.append(step)
        return step <= 0.25, 0.0, 1.0

    assert run(None, unexpected, evaluate, limit=1) == (True, 1, 0.0)
    assert steps == [1.0, 0.5, 0.25]
    assert run(None, unexpected, lambda _: (False, 0.0, 1.0)) == (False, 1, inf)


def test_secant_rebuilds_every_trial_from_the_same_base():
    # A direction of 4 overshoots the root of R(u) = 1 - u.
    trials = []

    def evaluate(step):
        trials.append(4 * step)
        return True, abs(1 - trials[-1]), 1.0

    def work():
        return 4 * (1 - trials[-1]) if trials else 4

    result = run((True, 1.0, 1.0), lambda *_: None, evaluate, work=work)
    assert trials == [4.0, 1.0]
    assert result == (True, 1, 0.0)


def test_search_restores_best_trial_before_reporting_exhaustion():
    steps = []

    def evaluate(step):
        steps.append(step)
        return True, 1 + abs(0.5 - step), 1.0

    assert run(
        (True, 1.0, 1.0), lambda *_: None, evaluate, work=lambda: 0.0, limit=1
    ) == (False, 1, 1.0)
    assert steps[-1] == 0.5
    assert len(steps) > 3


@pytest.mark.parametrize("value", [nan, inf, -1.0])
def test_bad_reduction_cannot_be_accepted(value):
    assert force_error(value, 1, float) == (inf, inf)
    assert force_error(0.0, value, float) == (inf, inf)
    assert run((True, 0.0, value), unexpected, unexpected) == (False, 0, inf)
    assert run((True, value, 1.0), unexpected, unexpected) == (False, 0, inf)


def test_predictor_backtracks_when_first_error_is_nonfinite():
    steps = []

    def evaluate(step):
        steps.append(step)
        if step == 1.0:
            return True, nan, 1.0
        return True, 0.0, 1.0

    assert run(None, unexpected, evaluate, limit=1) == (True, 1, 0.0)
    assert steps == [1.0, 0.5]


def test_line_search_recovers_after_invalid_step_inside_secant_bracket():
    steps = []
    work_value = [10.0]

    def evaluate(step):
        steps.append(step)
        if step == 1.0:
            work_value[0] = -10.0
            return True, 2.0, 1.0
        if len(steps) == 2:
            # Interpolated midpoint inside bracket reports an invalid evaluation.
            return False, inf, 1.0
        work_value[0] = 0.0
        return True, 0.0, 1.0

    result = run(
        (True, 1.0, 1.0),
        lambda *_: None,
        evaluate,
        work=lambda: work_value[0],
        limit=1,
    )
    assert result == (True, 1, 0.0)
    assert steps == [1.0, 0.5, 0.25]


def test_invalid_trials_do_not_read_work_or_replace_the_best_trial():
    steps = []
    work_calls = []

    def evaluate(step):
        steps.append(step)
        return step == 1, 2.0, 1.0

    def work():
        work_calls.append(len(steps))
        return 1.0 if not steps else -3.0

    result = run((True, 1.0, 1.0), lambda *_: None, evaluate, work=work, limit=1)
    assert result == (False, 1, 2.0)
    assert work_calls == [0, 1]
    assert steps == [1, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 1]
