"""Unified Planning integration of the Forbid-Iterative (FI) planners."""

from .fi_base import FIMixin, get_fi_root
from .fi import FIDiversePlanner, FITopKPlanner, FITopQPlanner

# Names under which register() adds the engines to the UP factory.
ENGINES = {
    "fi-topk": "FITopKPlanner",
    "fi-topq": "FITopQPlanner",
    "fi-diverse": "FIDiversePlanner",
}


def register(environment=None):
    """Adds the FI engines to the factory of the given (default: global) UP environment."""
    import unified_planning as up

    env = environment if environment is not None else up.environment.get_environment()
    for name, cls in ENGINES.items():
        if name not in env.factory.engines:
            env.factory.add_engine(name, __name__, cls)
    return env


__all__ = ["FIMixin", "FITopKPlanner", "FITopQPlanner", "FIDiversePlanner",
           "get_fi_root", "register", "ENGINES"]
