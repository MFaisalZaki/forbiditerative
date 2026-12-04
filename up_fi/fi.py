"""The FI engines for the Unified Planning library."""

from typing import Dict, Optional

import unified_planning as up
from unified_planning.engines import OptimalityGuarantee
from unified_planning.engines import PlanGenerationResultStatus as ResultStatus

from .fi_base import FIMixin


class FITopKPlanner(FIMixin):
    """Top-k planner (FI ``topk``).

    As an ``AnytimePlanner``: the ``number_of_plans`` cheapest plans (fewer if fewer
    exist), cheapest first. As a ``OneshotPlanner``: one cost-optimal plan.

    With a ``quality_bound``, only plans of cost at most ``quality_bound`` times the
    optimal cost are searched for, so the planner stops when there are no more of
    them instead of going on to ``number_of_plans`` costlier ones.
    """

    _fi_planner = "topk"

    def __init__(self, number_of_plans: int = 1, quality_bound: Optional[float] = None, **kwargs):
        super().__init__(number_of_plans=number_of_plans, quality_bound=quality_bound, **kwargs)

    @property
    def name(self) -> str:
        return "FI-topk"

    @staticmethod
    def satisfies(optimality_guarantee: OptimalityGuarantee) -> bool:
        return True

    def _planner_args(self, oneshot: bool) -> Dict:
        if oneshot:
            return {"number_of_plans": 1}
        # FI hands the bound to the search of every iteration after the first.
        return {"number_of_plans": self._number_of_plans, "quality_bound": self._quality_bound}

    def _solved_status(self, problem) -> ResultStatus:
        return ResultStatus.SOLVED_OPTIMALLY if problem.quality_metrics else ResultStatus.SOLVED_SATISFICING

    def _sort_plans_by_cost(self) -> bool:
        return True


class FITopQPlanner(FIMixin):
    """Top-quality planners.

    As an ``AnytimePlanner``: all plans of cost at most ``quality_bound`` times the
    optimal cost (at most ``number_of_plans`` of them, if given), cheapest first.
    As a ``OneshotPlanner``: one cost-optimal plan.

    ``variant`` selects the computational problem:

    * ``"unordered"`` (default): unordered top-quality, one plan per multiset of actions,
    * ``"subset"``: subset top-quality,
    * ``"submultiset"``: submultiset top-quality,
    * ``"topk"``: top-quality (all plans), computed via top-k,
    * ``"unordered-topq"``: top-quality (all plans), computed via unordered top-quality.
    """

    VARIANTS = {
        "unordered": "unordered_topq",
        "subset": "subsets_topq",
        "submultiset": "submultisets_topq",
        "topk": "topq_via_topk",
        "unordered-topq": "topq_via_unordered_topq",
    }

    def __init__(self, quality_bound: float = 1.0, number_of_plans: Optional[int] = None,
                 variant: str = "unordered", **kwargs):
        if variant not in self.VARIANTS:
            raise up.exceptions.UPUsageError("variant must be one of " + ", ".join(self.VARIANTS))
        super().__init__(number_of_plans=number_of_plans, quality_bound=quality_bound, **kwargs)
        self._variant = variant
        self._fi_planner = self.VARIANTS[variant]

    @property
    def name(self) -> str:
        return "FI-topq-%s" % self._variant

    @staticmethod
    def satisfies(optimality_guarantee: OptimalityGuarantee) -> bool:
        return True

    def _planner_args(self, oneshot: bool) -> Dict:
        if oneshot:
            return {"quality_bound": 1.0, "number_of_plans": 1}
        return {"quality_bound": self._quality_bound, "number_of_plans": self._number_of_plans}

    def _solved_status(self, problem) -> ResultStatus:
        return ResultStatus.SOLVED_OPTIMALLY if problem.quality_metrics else ResultStatus.SOLVED_SATISFICING

    def _sort_plans_by_cost(self) -> bool:
        return True


class FIDiversePlanner(FIMixin):
    """Agile diverse planner (FI ``diverse``).

    Returns up to ``number_of_plans`` plans that pairwise differ as multisets of
    actions. The plans are not guaranteed to be optimal.
    """

    _fi_planner = "diverse"

    def __init__(self, number_of_plans: int = 1, **kwargs):
        super().__init__(number_of_plans=number_of_plans, **kwargs)

    @property
    def name(self) -> str:
        return "FI-diverse"

    def _planner_args(self, oneshot: bool) -> Dict:
        return {"number_of_plans": 1 if oneshot else self._number_of_plans}
