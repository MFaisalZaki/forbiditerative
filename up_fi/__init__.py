"""Unified Planning integration of the Forbid-Iterative (FI) planners.

The engines can be used directly::

    from up_fi import FITopKPlanner
    with FITopKPlanner(number_of_plans=10) as planner:
        for result in planner.get_solutions(problem):
            print(result.plan)

or, after calling :func:`register`, through the UP factory::

    import up_fi
    up_fi.register()
    with AnytimePlanner(name="fi-topk", params={"number_of_plans": 10}) as planner:
        ...
"""

from .engine import (
    FIBasePlanner,
    FITopKPlanner,
    FITopQPlanner,
    FIDiversePlanner,
    find_build_dir,
)

ENGINES = {
    "fi-topk": "FITopKPlanner",
    "fi-topq": "FITopQPlanner",
    "fi-diverse": "FIDiversePlanner",
}


def register(environment=None):
    """Register the FI engines in the factory of the given (or the global) UP environment."""
    import unified_planning as up

    env = environment if environment is not None else up.environment.get_environment()
    for name, cls in ENGINES.items():
        if name not in env.factory.engines:
            env.factory.add_engine(name, __name__, cls)
    return env


__all__ = [
    "FIBasePlanner",
    "FITopKPlanner",
    "FITopQPlanner",
    "FIDiversePlanner",
    "find_build_dir",
    "register",
    "ENGINES",
]
