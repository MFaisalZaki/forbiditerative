"""Tests of the Unified Planning integration (``up_fi``)."""
import time
from pathlib import Path

import pytest

up = pytest.importorskip("unified_planning")

from unified_planning.engines import PlanGenerationResultStatus as Status  # noqa: E402
from unified_planning.io import PDDLReader  # noqa: E402
from unified_planning.shortcuts import (  # noqa: E402
    AnytimePlanner,
    BoolType,
    Fluent,
    InstantaneousAction,
    MinimizeActionCosts,
    Not,
    OneshotPlanner,
    PlanValidator,
    Problem,
)

import up_fi  # noqa: E402

try:
    up_fi.get_fi_root()
except Exception:  # pragma: no cover
    pytest.skip("The FI planner is not built", allow_module_level=True)


BENCHMARKS = Path(__file__).parent / "benchmark"


@pytest.fixture(scope="module")
def logistics():
    path = BENCHMARKS / "logistics-unittest"
    return PDDLReader().parse_problem(str(path / "domain.pddl"), str(path / "p01.pddl"))


def assert_valid(problem, plans):
    with PlanValidator(problem_kind=problem.kind) as validator:
        for plan in plans:
            assert validator.validate(problem, plan), plan


def plan_key(plan):
    return tuple(str(a) for a in plan.actions)


COSTS = {"a": 1, "b": 5, "c": 1, "d": 1}


def cost(plan):
    return sum(COSTS[a.action.name] for a in plan.actions)


def costs_problem():
    """Goal x. a: cost 1, sets x; b: cost 5, sets x; c: cost 1, sets y; d: cost 1, sets x if y.

    Plans: a (1), c;d (2), c;a (2), b (5), c;b (6).
    """
    x, y = Fluent("x", BoolType()), Fluent("y", BoolType())
    problem = Problem("costs")
    problem.add_fluent(x, default_initial_value=False)
    problem.add_fluent(y, default_initial_value=False)
    actions = {}
    for name, pre, eff in [("a", None, x), ("b", None, x), ("c", None, y), ("d", y, x)]:
        act = InstantaneousAction(name)
        if pre is not None:
            act.add_precondition(pre)
        act.add_precondition(Not(x))
        if name == "c":
            act.add_precondition(Not(y))
        act.add_effect(eff, True)
        problem.add_action(act)
        actions[act] = COSTS[name]
    problem.add_goal(x)
    problem.add_quality_metric(MinimizeActionCosts(actions))
    return problem


def test_bundled_planner():
    root = up_fi.get_fi_root()
    assert (root / "builds" / "release" / "bin" / "downward").exists()
    assert (root / "forbiditerative" / "plan.py").exists()
    assert (root / "driver" / "main.py").exists()


def test_oneshot_topk_is_optimal(logistics):
    with up_fi.FITopKPlanner() as planner:
        result = planner.solve(logistics)
    assert result.status in (Status.SOLVED_OPTIMALLY, Status.SOLVED_SATISFICING)
    assert len(result.plan.actions) == 20
    assert_valid(logistics, [result.plan])


def test_anytime_topk(logistics):
    with up_fi.FITopKPlanner(number_of_plans=5) as planner:
        results = list(planner.get_solutions(logistics))
    assert len(results) == 5
    assert all(r.status == Status.INTERMEDIATE for r in results[:-1])
    assert results[-1].status in (Status.SOLVED_OPTIMALLY, Status.SOLVED_SATISFICING)
    plans = [r.plan for r in results]
    assert len({plan_key(p) for p in plans}) == 5
    assert all(len(p.actions) == 20 for p in plans)
    assert_valid(logistics, plans)


def test_topk_with_action_costs():
    problem = costs_problem()
    with up_fi.FITopKPlanner(number_of_plans=10) as planner:
        plans = planner.get_all_plans(problem)
    names = {tuple(a.action.name for a in p.actions) for p in plans}
    assert names == {("a",), ("c", "d"), ("c", "a"), ("b",), ("c", "b")}
    costs = [cost(p) for p in plans]
    assert costs == sorted(costs) == [1, 2, 2, 5, 6]
    assert_valid(problem, plans)
    with up_fi.FITopKPlanner() as planner:
        result = planner.solve(problem)
    assert result.status == Status.SOLVED_OPTIMALLY
    assert [a.action.name for a in result.plan.actions] == ["a"]


def test_topk_within_a_quality_bound():
    problem = costs_problem()
    with up_fi.FITopKPlanner(number_of_plans=10, quality_bound=2.0) as planner:
        results = list(planner.get_solutions(problem))
    names = {tuple(a.action.name for a in r.plan.actions) for r in results}
    assert names == {("a",), ("c", "d"), ("c", "a")}
    assert results[-1].status == Status.SOLVED_OPTIMALLY
    assert results[-1].metrics["no_more_plans"] == "True"
    with up_fi.FITopKPlanner(number_of_plans=2, quality_bound=2.0) as planner:
        results = list(planner.get_solutions(problem))
    assert [cost(r.plan) for r in results] == [1, 2]
    assert results[-1].metrics["no_more_plans"] == "False"


@pytest.mark.parametrize("variant", ["unordered", "subset", "submultiset"])
def test_topq(variant):
    problem = costs_problem()
    with up_fi.FITopQPlanner(quality_bound=2.0, variant=variant) as planner:
        plans = planner.get_all_plans(problem)
    names = {tuple(a.action.name for a in p.actions) for p in plans}
    assert all(cost(p) <= 2 for p in plans)
    if variant == "unordered":
        # One representative per multiset of actions.
        assert {tuple(sorted(n)) for n in names} == {("a",), ("c", "d"), ("a", "c")}
        assert len(plans) == 3
    else:
        # Sub(multi)set top-quality: c;a is a superset of a and is dropped.
        assert {tuple(sorted(n)) for n in names} == {("a",), ("c", "d")}
    assert_valid(problem, plans)


def test_diverse(logistics):
    with up_fi.FIDiversePlanner(number_of_plans=3) as planner:
        results = list(planner.get_solutions(logistics))
    assert len(results) == 3
    assert results[-1].status == Status.SOLVED_SATISFICING
    plans = [r.plan for r in results]
    assert len({plan_key(p) for p in plans}) == 3
    assert_valid(logistics, plans)


def test_unsolvable():
    x, y = Fluent("x", BoolType()), Fluent("y", BoolType())
    problem = Problem("unsolvable")
    problem.add_fluent(x, default_initial_value=False)
    problem.add_fluent(y, default_initial_value=False)
    act = InstantaneousAction("set_x")
    act.add_precondition(y)
    act.add_effect(x, True)
    problem.add_action(act)
    problem.add_goal(x)
    with up_fi.FITopKPlanner() as planner:
        result = planner.solve(problem)
    assert result.plan is None
    assert result.status == Status.UNSOLVABLE_PROVEN


def test_timeout_returns_plans_found_so_far(logistics):
    # Top-quality via top-k enumerates *all* optimal plans, which takes long here.
    timeout = 3
    start = time.time()
    with up_fi.FITopQPlanner(quality_bound=1.0, variant="topk", timeout_grace_period=5) as planner:
        results = list(planner.get_solutions(logistics, timeout=timeout))
    assert results[-1].status == Status.TIMEOUT
    # Generous bound: time limit + grace period + parsing the found plans.
    assert time.time() - start < timeout + 5 + 30


def test_factory_registration(logistics):
    up_fi.register()
    with OneshotPlanner(name="fi-topk") as planner:
        assert planner.solve(logistics).plan is not None
    with AnytimePlanner(name="fi-diverse", params={"number_of_plans": 2}) as planner:
        assert len(list(planner.get_solutions(logistics))) == 2


def test_upper_case_runs_dir_is_rejected(logistics, monkeypatch, tmp_path):
    monkeypatch.setenv("UP_FI_RUNS_DIR", str(tmp_path / "Upper"))
    with pytest.raises(up.exceptions.UPUsageError):
        up_fi.FITopKPlanner().solve(logistics)
