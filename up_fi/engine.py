"""Unified Planning engines wrapping the Forbid-Iterative (FI) planners.

Every engine writes the UP problem to PDDL, runs ``python -m forbiditerative.plan``
in a fresh temporary directory and reads the plans back from the JSON results file.
Only portable primitives are used (``tempfile``, ``subprocess``, threads and POSIX
process groups), so the engines work on Linux and macOS.
"""

import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import IO, Callable, Dict, Iterator, List, Optional, Tuple, Union

import unified_planning as up
from unified_planning.engines import (
    Credits,
    Engine,
    LogLevel,
    LogMessage,
    OptimalityGuarantee,
    PlanGenerationResult,
    PlanGenerationResultStatus as ResultStatus,
)
from unified_planning.engines.mixins import (
    AnytimeGuarantee,
    AnytimePlannerMixin,
    OneshotPlannerMixin,
)
from unified_planning.io import PDDLReader, PDDLWriter
from unified_planning.model import ProblemKind

import forbiditerative


OutputStream = Optional[Union[Tuple[IO[str], IO[str]], IO[str]]]

_REORDERING_METHODS = ("NONE", "NEIGHBOURS_INTERFERE", "NAIVE_ALL_DFS_NODUP")

# Printed by forbiditerative.plan when the external planner proved that there
# are no (more) plans.
_UNSOLVABLE_MARKER = "External planner proved that there are no more plans"

credits = {
    "name": "Forbid-Iterative (FI)",
    "author": "Michael Katz, Shirin Sohrabi, Octavian Udrea, Dominik Winterer",
    "contact": "michael.katz1@ibm.com",
    "website": "https://github.com/IBM/forbiditerative",
    "license": "GPLv3",
    "short_description": "Forbid-Iterative planners for top-k, top-quality and diverse planning.",
    "long_description": (
        "Forbid-Iterative (FI) planners obtain multiple plans by iteratively "
        "reformulating the planning task so that previously found plans are "
        "forbidden. The collection contains planners for top-k, (unordered, "
        "subset and submultiset) top-quality and diverse planning."
    ),
}


# --------------------------------------------------------------------------- #
# Locating the planner binaries
# --------------------------------------------------------------------------- #

def _package_root() -> Path:
    """Directory that contains the ``forbiditerative`` and ``driver`` packages."""
    return Path(forbiditerative.__file__).resolve().parent.parent


def find_build_dir() -> Path:
    """Return the directory that holds the compiled FI binaries.

    Looks, in order, at ``$FI_BUILD_DIR``, the installed package
    (``forbiditerative/builds/release/bin``) and a source checkout
    (``<repo>/builds/release/bin``, created by ``./build.py``).
    """
    pkg = Path(forbiditerative.__file__).resolve().parent
    candidates = []
    if os.environ.get("FI_BUILD_DIR"):
        candidates.append(Path(os.environ["FI_BUILD_DIR"]))
    candidates += [
        pkg / "builds" / "release" / "bin",
        pkg.parent / "builds" / "release" / "bin",
    ]
    for candidate in candidates:
        if (candidate / "downward").is_file() or (candidate / "downward.exe").is_file():
            return candidate
    raise up.exceptions.UPException(
        "Could not find the FI planner binaries (looked in: %s). Build them with "
        "'./build.py' in a source checkout, install the package with 'pip install .', "
        "or point FI_BUILD_DIR to the directory containing the 'downward' binary."
        % ", ".join(str(c) for c in candidates)
    )


# --------------------------------------------------------------------------- #
# Running the planner
# --------------------------------------------------------------------------- #

def _popen_group_kwargs() -> Dict:
    if os.name == "posix":
        return {"start_new_session": True}
    return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}  # type: ignore[attr-defined]


def _terminate(process: subprocess.Popen, grace_period: float = 5.0):
    """SIGTERM the process group (the FI driver forwards it to its own planner
    processes and exits); SIGKILL whatever is left after the grace period."""
    if process.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.send_signal(signal.CTRL_BREAK_EVENT)  # type: ignore[attr-defined]
        process.wait(timeout=grace_period)
        return
    except subprocess.TimeoutExpired:
        pass
    except (ProcessLookupError, PermissionError, OSError):
        return
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _run(
    cmd: List[str],
    cwd: str,
    env: Dict[str, str],
    timeout: Optional[float],
    output_stream: OutputStream,
    on_start: Callable[[subprocess.Popen], None],
) -> Tuple[bool, str, str, int]:
    """Run ``cmd``; returns (timed_out, stdout, stderr, returncode)."""
    if isinstance(output_stream, tuple):
        sinks = list(output_stream)
    else:
        sinks = [output_stream, output_stream]

    process = subprocess.Popen(
        cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **_popen_group_kwargs()
    )
    on_start(process)
    captured: List[List[str]] = [[], []]

    def pump(idx: int, stream):
        for raw in iter(stream.readline, b""):
            line = raw.decode(errors="replace").replace("\r\n", "\n")
            captured[idx].append(line)
            sink = sinks[idx]
            if sink is not None:
                sink.write(line)
        stream.close()

    threads = [
        threading.Thread(target=pump, args=(0, process.stdout), daemon=True),
        threading.Thread(target=pump, args=(1, process.stderr), daemon=True),
    ]
    for thread in threads:
        thread.start()

    timed_out = False
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate(process)
        process.wait()
    finally:
        # Never leave planner processes behind (e.g. on KeyboardInterrupt).
        _terminate(process)
    for thread in threads:
        thread.join(timeout=5.0)
    return timed_out, "".join(captured[0]), "".join(captured[1]), process.returncode


# --------------------------------------------------------------------------- #
# Engines
# --------------------------------------------------------------------------- #

class FIBasePlanner(Engine, OneshotPlannerMixin, AnytimePlannerMixin):
    """Common machinery of the FI engines.

    As a ``OneshotPlanner`` the engine returns the first (for top-k/top-quality:
    a cost-optimal) plan. As an ``AnytimePlanner`` it returns every plan found by
    FI: all plans but the last one have status ``INTERMEDIATE``; the last result
    carries the final status. ``get_all_plans`` returns them as a list.

    Common parameters:

    * ``symmetries``: extend found plans with structural symmetries (default ``True``).
    * ``reordering``: plan reordering method used to extend plans (top-k), one of
      ``NONE``, ``NEIGHBOURS_INTERFERE``, ``NAIVE_ALL_DFS_NODUP`` (default).
    * ``upper_bound_on_number_of_plans``: hard bound on the number of plans (top-quality).
    * ``extra_args``: additional raw arguments for ``forbiditerative.plan``.
    * ``timeout_grace_period``: seconds the planner gets after ``timeout`` to write the
      plans found so far before it is killed (default 5).
    * ``verbose``: do not suppress the output of the underlying planners.
    """

    _fi_planner: str = ""

    def __init__(
        self,
        number_of_plans: Optional[int] = None,
        quality_bound: Optional[float] = None,
        symmetries: bool = True,
        reordering: str = "NAIVE_ALL_DFS_NODUP",
        upper_bound_on_number_of_plans: Optional[int] = None,
        extra_args: Optional[List[str]] = None,
        timeout_grace_period: float = 5.0,
        verbose: bool = False,
    ):
        Engine.__init__(self)
        OneshotPlannerMixin.__init__(self)
        AnytimePlannerMixin.__init__(self)
        if number_of_plans is not None and int(number_of_plans) < 1:
            raise up.exceptions.UPUsageError("number_of_plans must be >= 1")
        if quality_bound is not None and float(quality_bound) < 1.0:
            raise up.exceptions.UPUsageError("quality_bound must be >= 1.0")
        if reordering not in _REORDERING_METHODS:
            raise up.exceptions.UPUsageError(
                "reordering must be one of %s" % ", ".join(_REORDERING_METHODS)
            )
        self._number_of_plans = None if number_of_plans is None else int(number_of_plans)
        self._quality_bound = None if quality_bound is None else float(quality_bound)
        self._symmetries = symmetries
        self._reordering = reordering
        self._upper_bound = upper_bound_on_number_of_plans
        self._extra_args = list(extra_args or [])
        self._grace = float(timeout_grace_period)
        self._verbose = verbose
        self._process: Optional[subprocess.Popen] = None

    # ----------------------------------------------------------------- UP API

    @staticmethod
    def get_credits(**kwargs) -> Optional[Credits]:
        return Credits(**credits)

    @staticmethod
    def supported_kind() -> ProblemKind:
        kind = ProblemKind(version=2)
        kind.set_problem_class("ACTION_BASED")
        kind.set_typing("FLAT_TYPING")
        kind.set_typing("HIERARCHICAL_TYPING")
        kind.set_conditions_kind("NEGATIVE_CONDITIONS")
        kind.set_conditions_kind("DISJUNCTIVE_CONDITIONS")
        kind.set_conditions_kind("EXISTENTIAL_CONDITIONS")
        kind.set_conditions_kind("UNIVERSAL_CONDITIONS")
        kind.set_conditions_kind("EQUALITIES")
        kind.set_effects_kind("STATIC_FLUENTS_IN_BOOLEAN_ASSIGNMENTS")
        kind.set_effects_kind("FLUENTS_IN_BOOLEAN_ASSIGNMENTS")
        kind.set_quality_metrics("ACTIONS_COST")
        kind.set_actions_cost_kind("STATIC_FLUENTS_IN_ACTIONS_COST")
        kind.set_actions_cost_kind("INT_NUMBERS_IN_ACTIONS_COST")
        kind.set_quality_metrics("PLAN_LENGTH")
        return kind

    @classmethod
    def supports(cls, problem_kind: ProblemKind) -> bool:
        return problem_kind <= cls.supported_kind()

    @staticmethod
    def satisfies(optimality_guarantee: OptimalityGuarantee) -> bool:
        return optimality_guarantee == OptimalityGuarantee.SATISFICING

    @staticmethod
    def ensures(anytime_guarantee: AnytimeGuarantee) -> bool:
        return False

    def _solve(
        self,
        problem: "up.model.AbstractProblem",
        heuristic=None,
        timeout: Optional[float] = None,
        output_stream: OutputStream = None,
    ) -> PlanGenerationResult:
        if heuristic is not None:
            self._warn("heuristic")
        results = self._run_fi(problem, timeout, output_stream, oneshot=True)
        # The first plan is the best one (cost-optimal for top-k/top-quality).
        return PlanGenerationResult(
            results[-1].status,
            results[0].plan,
            engine_name=self.name,
            metrics=results[-1].metrics,
            log_messages=results[-1].log_messages,
        )

    def _get_solutions(
        self,
        problem: "up.model.AbstractProblem",
        timeout: Optional[float] = None,
        output_stream: Optional[IO[str]] = None,
    ) -> Iterator[PlanGenerationResult]:
        yield from self._run_fi(problem, timeout, output_stream, oneshot=False)

    def get_all_plans(
        self,
        problem: "up.model.AbstractProblem",
        timeout: Optional[float] = None,
        output_stream: OutputStream = None,
    ) -> List["up.plans.Plan"]:
        """Convenience method: run the planner and return the list of found plans."""
        return [r.plan for r in self.get_solutions(problem, timeout, output_stream) if r.plan is not None]

    # ------------------------------------------------------- planner specific

    def _planner_args(self, oneshot: bool) -> List[str]:
        raise NotImplementedError

    def _solved_status(self, problem) -> ResultStatus:
        return ResultStatus.SOLVED_SATISFICING

    def _sort_plans_by_cost(self) -> bool:
        return False

    def _warn(self, what: str):
        import warnings

        warnings.warn("%s does not support the '%s' parameter; it is ignored." % (self.name, what))

    # ---------------------------------------------------------------- running

    def _build_cmd(self, domain: str, problem: str, results: str, timeout: Optional[float], oneshot: bool) -> List[str]:
        cmd = [
            sys.executable, "-B", "-m", "forbiditerative.plan",
            "--build", str(find_build_dir()),
            "--planner", self._fi_planner,
            "--domain", domain,
            "--problem", problem,
        ]
        cmd += self._planner_args(oneshot)
        if self._symmetries:
            cmd.append("--symmetries")
        cmd += ["--reordering", self._reordering]
        if self._upper_bound is not None:
            cmd += ["--upper-bound-on-number-of-plans", str(int(self._upper_bound))]
        cmd += ["--use-local-folder", "--clean-local-folder", "--plans-as-json", "--results-file", results]
        if not self._verbose:
            cmd.append("--suppress-planners-output")
        if timeout is not None:
            cmd += ["--overall-time-limit", str(max(timeout, 0.0))]
        cmd += self._extra_args
        return cmd

    def _env(self, tempdir: str) -> Dict[str, str]:
        env = dict(os.environ)
        root = str(_package_root())
        env["PYTHONPATH"] = os.pathsep.join([root] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        env["FI_PLANNER_RUNS"] = os.path.join(tempdir, "planner_runs")
        env["PYTHONUNBUFFERED"] = "1"
        return env

    def _set_process(self, process: subprocess.Popen):
        self._process = process

    def _run_fi(
        self,
        problem: "up.model.AbstractProblem",
        timeout: Optional[float],
        output_stream: OutputStream,
        oneshot: bool,
    ) -> List[PlanGenerationResult]:
        assert isinstance(problem, up.model.Problem)
        writer = PDDLWriter(problem, needs_requirements=True, rewrite_bool_assignments=True)
        with tempfile.TemporaryDirectory(prefix="up_fi_") as tempdir:
            domain_file = os.path.join(tempdir, "domain.pddl")
            problem_file = os.path.join(tempdir, "problem.pddl")
            results_file = os.path.join(tempdir, "results.json")
            writer.write_domain(domain_file)
            writer.write_problem(problem_file)

            cmd = self._build_cmd(domain_file, problem_file, results_file, timeout, oneshot)
            hard_timeout = None if timeout is None else timeout + self._grace
            start = time.time()
            try:
                killed, out, err, retval = _run(
                    cmd, tempdir, self._env(tempdir), hard_timeout, output_stream, self._set_process
                )
            finally:
                self._process = None
            elapsed = time.time() - start

            raw_plans = []
            if os.path.isfile(results_file) and os.path.getsize(results_file) > 0:
                with open(results_file, encoding="utf-8") as f:
                    raw_plans = json.load(f).get("plans", [])

        reader = PDDLReader(problem.environment)
        indexed = list(enumerate(raw_plans))
        if self._sort_plans_by_cost():
            indexed.sort(key=lambda p: (p[1].get("cost") is None, p[1].get("cost") or 0, p[0]))
        plans = []
        for _, raw in indexed:
            plan_str = "\n".join("(%s)" % a for a in raw.get("actions", []))
            plans.append(reader.parse_plan_string(problem, plan_str, writer.get_item_named))

        timed_out = killed or (timeout is not None and elapsed >= timeout)
        logs = [LogMessage(LogLevel.INFO, out), LogMessage(LogLevel.ERROR, err)]
        metrics = {
            "engine_internal_time": str(elapsed),
            "number_of_plans": str(len(plans)),
        }

        if plans:
            if timed_out and not oneshot:
                final = ResultStatus.TIMEOUT
            else:
                final = self._solved_status(problem)
        elif timed_out:
            final = ResultStatus.TIMEOUT
        elif _UNSOLVABLE_MARKER in out:
            final = ResultStatus.UNSOLVABLE_PROVEN
        else:
            final = ResultStatus.INTERNAL_ERROR

        if not plans:
            return [PlanGenerationResult(final, None, engine_name=self.name, metrics=metrics, log_messages=logs)]
        results = [
            PlanGenerationResult(ResultStatus.INTERMEDIATE, plan, engine_name=self.name)
            for plan in plans[:-1]
        ]
        results.append(PlanGenerationResult(final, plans[-1], engine_name=self.name, metrics=metrics, log_messages=logs))
        return results

    def _destroy(self):
        if self._process is not None:
            _terminate(self._process)
            self._process = None


class FITopKPlanner(FIBasePlanner):
    """FI top-k planner (``forbiditerative.plan --planner topk``).

    Returns the ``number_of_plans`` cheapest plans (fewer if fewer exist), in
    non-decreasing order of cost. As a ``OneshotPlanner`` it computes a single
    cost-optimal plan.
    """

    _fi_planner = "topk"

    def __init__(self, number_of_plans: int = 1, **kwargs):
        super().__init__(number_of_plans=number_of_plans, **kwargs)

    @property
    def name(self) -> str:
        return "FI-topk"

    @staticmethod
    def satisfies(optimality_guarantee: OptimalityGuarantee) -> bool:
        return True

    def _planner_args(self, oneshot: bool) -> List[str]:
        k = 1 if oneshot else self._number_of_plans
        return ["--number-of-plans", str(k)]

    def _solved_status(self, problem) -> ResultStatus:
        if problem.quality_metrics:
            return ResultStatus.SOLVED_OPTIMALLY
        return ResultStatus.SOLVED_SATISFICING

    def _sort_plans_by_cost(self) -> bool:
        return True


class FITopQPlanner(FIBasePlanner):
    """FI top-quality planners.

    Returns all plans whose cost is at most ``quality_bound`` times the optimal
    cost (optionally at most ``number_of_plans`` of them).

    ``variant`` selects the computational problem:

    * ``"unordered"`` (default): unordered top-quality (``unordered_topq``),
    * ``"subset"``: subset top-quality (``subsets_topq``),
    * ``"submultiset"``: submultiset top-quality (``submultisets_topq``),
    * ``"topk"``: top-quality via top-k (``topq_via_topk``),
    * ``"unordered-topq"``: top-quality via unordered top-quality (``topq_via_unordered_topq``).
    """

    _VARIANTS = {
        "unordered": "unordered_topq",
        "subset": "subsets_topq",
        "submultiset": "submultisets_topq",
        "topk": "topq_via_topk",
        "unordered-topq": "topq_via_unordered_topq",
    }

    def __init__(
        self,
        quality_bound: float = 1.0,
        number_of_plans: Optional[int] = None,
        variant: str = "unordered",
        **kwargs,
    ):
        if variant not in self._VARIANTS:
            raise up.exceptions.UPUsageError(
                "variant must be one of %s" % ", ".join(self._VARIANTS)
            )
        super().__init__(number_of_plans=number_of_plans, quality_bound=quality_bound, **kwargs)
        self._variant = variant
        self._fi_planner = self._VARIANTS[variant]

    @property
    def name(self) -> str:
        return "FI-topq-%s" % self._variant

    @staticmethod
    def satisfies(optimality_guarantee: OptimalityGuarantee) -> bool:
        return True

    def _planner_args(self, oneshot: bool) -> List[str]:
        if oneshot:
            return ["--quality-bound", "1.0", "--number-of-plans", "1"]
        args = ["--quality-bound", repr(self._quality_bound)]
        if self._number_of_plans is not None:
            args += ["--number-of-plans", str(self._number_of_plans)]
        return args

    def _solved_status(self, problem) -> ResultStatus:
        if problem.quality_metrics:
            return ResultStatus.SOLVED_OPTIMALLY
        return ResultStatus.SOLVED_SATISFICING

    def _sort_plans_by_cost(self) -> bool:
        return True


class FIDiversePlanner(FIBasePlanner):
    """FI agile diverse planner (``forbiditerative.plan --planner diverse``).

    Returns up to ``number_of_plans`` plans that pairwise differ as multisets of
    actions. Plans are not guaranteed to be optimal.
    """

    _fi_planner = "diverse"

    def __init__(self, number_of_plans: int = 1, **kwargs):
        super().__init__(number_of_plans=number_of_plans, **kwargs)

    @property
    def name(self) -> str:
        return "FI-diverse"

    def _planner_args(self, oneshot: bool) -> List[str]:
        k = 1 if oneshot else self._number_of_plans
        return ["--number-of-plans", str(k)]
