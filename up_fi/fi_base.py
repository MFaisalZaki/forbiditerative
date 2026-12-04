"""Common machinery of the FI engines: running the bundled planner and reading its plans."""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import warnings
from pathlib import Path
from typing import IO, Dict, Iterator, List, Optional, Tuple, Union

import unified_planning as up
from unified_planning.engines import (
    Credits,
    Engine,
    LogLevel,
    LogMessage,
    OptimalityGuarantee,
    PlanGenerationResult,
)
from unified_planning.engines import PlanGenerationResultStatus as ResultStatus
from unified_planning.engines.mixins import (
    AnytimeGuarantee,
    AnytimePlannerMixin,
    OneshotPlannerMixin,
)
from unified_planning.io import PDDLReader, PDDLWriter
from unified_planning.model import ProblemKind


OutputStream = Optional[Union[Tuple[IO[str], IO[str]], IO[str]]]

REORDERING_METHODS = ("NONE", "NEIGHBOURS_INTERFERE", "NAIVE_ALL_DFS_NODUP")

# Logged by FI when the external planner proved that there are no (more) plans.
_UNSOLVABLE_MARKER = "External planner proved that there are no more plans"

credits = {
    "name": "Forbid-Iterative (FI)",
    "author": "Michael Katz, Shirin Sohrabi, Octavian Udrea, Dominik Winterer "
              "(cf. https://github.com/IBM/forbiditerative/blob/master/README.md)",
    "contact": "michael.katz1@ibm.com (for the FI planner)",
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
# Locating the bundled planner
# --------------------------------------------------------------------------- #

def get_fi_root() -> Path:
    """Directory with the bundled FI planner (``up_fi/fi``, or ``$UP_FI_HOME``)."""
    root = Path(os.environ.get("UP_FI_HOME") or Path(__file__).resolve().parent / "fi")
    if not (root / "builds" / "release" / "bin" / "downward").is_file():
        raise up.exceptions.UPException(
            "The FI planner was not found in %s. Install up_fi with 'pip install .', build it "
            "in place with 'python up_fi/_custom_build.py', or set UP_FI_HOME." % root
        )
    return root


def _new_runs_dir() -> str:
    # The FI search component lower-cases its command line, including the paths of
    # the plan files it reads, so this directory must not contain upper-case letters
    # (macOS' $TMPDIR, e.g. /var/folders/Ab/.../T, does).
    base = os.environ.get("UP_FI_RUNS_DIR")
    if not base:
        base = "/tmp" if os.path.isdir("/tmp") else tempfile.gettempdir()
    runs_dir = os.path.join(base, "up_fi_runs", uuid.uuid4().hex)
    if runs_dir != runs_dir.lower():
        # FI would silently find fewer plans (it cannot read back the plans it forbids).
        raise up.exceptions.UPUsageError(
            "The directory for FI's intermediate files (%s) contains upper-case characters, "
            "which FI does not support; set UP_FI_RUNS_DIR to a lower-case path." % runs_dir
        )
    return runs_dir


# --------------------------------------------------------------------------- #
# Running a subprocess (portable: threads + POSIX process groups)
# --------------------------------------------------------------------------- #

def _terminate(process: subprocess.Popen, grace_period: float = 5.0):
    """SIGTERM the process group (the runner forwards it to the external planner and
    exits); SIGKILL whatever is left after the grace period."""
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=grace_period)
        return
    except subprocess.TimeoutExpired:
        pass
    except (ProcessLookupError, PermissionError, OSError):
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _run(cmd, cwd, env, timeout, output_stream: OutputStream, engine) -> Tuple[bool, str, str, int]:
    """Runs ``cmd``; returns (killed_on_timeout, stdout, stderr, returncode)."""
    sinks = list(output_stream) if isinstance(output_stream, tuple) else [output_stream, output_stream]
    process = subprocess.Popen(
        cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True
    )
    engine._process = process
    captured: List[List[str]] = [[], []]

    def pump(idx, stream):
        for raw in iter(stream.readline, b""):
            line = raw.decode(errors="replace").replace("\r\n", "\n")
            captured[idx].append(line)
            if sinks[idx] is not None:
                sinks[idx].write(line)
        stream.close()

    threads = [threading.Thread(target=pump, args=(i, s), daemon=True)
               for i, s in enumerate((process.stdout, process.stderr))]
    for thread in threads:
        thread.start()
    killed = False
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        killed = True
    finally:
        # Also on KeyboardInterrupt: never leave planner processes behind.
        _terminate(process)
        process.wait()
        engine._process = None
    for thread in threads:
        thread.join(timeout=5.0)
    return killed, "".join(captured[0]), "".join(captured[1]), process.returncode


# --------------------------------------------------------------------------- #
# Base engine
# --------------------------------------------------------------------------- #

class FIMixin(Engine, OneshotPlannerMixin, AnytimePlannerMixin):
    """Base class of the FI engines.

    As a ``OneshotPlanner`` the engine returns the best plan found (for top-k and
    top-quality: a cost-optimal one). As an ``AnytimePlanner`` it returns all plans
    found by FI: all results but the last have status ``INTERMEDIATE``; the last one
    carries the final status. FI reports its plans when it terminates, so they are
    yielded once the run is over. If ``timeout`` expires, the plans found so far are
    returned and the final status is ``TIMEOUT``.
    """

    _fi_planner = ""

    def __init__(
        self,
        number_of_plans: Optional[int] = None,
        quality_bound: Optional[float] = None,
        symmetries: bool = True,
        reordering: str = "NAIVE_ALL_DFS_NODUP",
        upper_bound_on_number_of_plans: Optional[int] = None,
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
        if reordering not in REORDERING_METHODS:
            raise up.exceptions.UPUsageError("reordering must be one of " + ", ".join(REORDERING_METHODS))
        self._number_of_plans = None if number_of_plans is None else int(number_of_plans)
        self._quality_bound = None if quality_bound is None else float(quality_bound)
        self._symmetries = bool(symmetries)
        self._reordering = reordering
        self._upper_bound = upper_bound_on_number_of_plans
        self._grace = float(timeout_grace_period)
        self._verbose = bool(verbose)
        self._process: Optional[subprocess.Popen] = None

    # ------------------------------------------------------------------ UP API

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

    def _solve(self, problem, heuristic=None, timeout=None, output_stream: OutputStream = None):
        if heuristic is not None:
            warnings.warn("%s ignores the 'heuristic' parameter." % self.name)
        results = self._run_fi(problem, timeout, output_stream, oneshot=True)
        return PlanGenerationResult(
            results[-1].status,
            results[0].plan,
            engine_name=self.name,
            metrics=results[-1].metrics,
            log_messages=results[-1].log_messages,
        )

    def _get_solutions(self, problem, timeout=None, output_stream=None) -> Iterator[PlanGenerationResult]:
        yield from self._run_fi(problem, timeout, output_stream, oneshot=False)

    def get_all_plans(self, problem, timeout: Optional[float] = None,
                      output_stream: OutputStream = None) -> List["up.plans.Plan"]:
        """Runs the planner and returns the list of plans found."""
        return [r.plan for r in self.get_solutions(problem, timeout, output_stream) if r.plan is not None]

    def destroy(self):
        if self._process is not None:
            _terminate(self._process)
            self._process = None

    # ------------------------------------------------------ planner specific

    def _planner_args(self, oneshot: bool) -> Dict:
        raise NotImplementedError

    def _solved_status(self, problem) -> ResultStatus:
        return ResultStatus.SOLVED_SATISFICING

    def _sort_plans_by_cost(self) -> bool:
        return False

    # --------------------------------------------------------------- running

    def _run_fi(self, problem, timeout: Optional[float], output_stream: OutputStream,
                oneshot: bool) -> List[PlanGenerationResult]:
        assert isinstance(problem, up.model.Problem)
        fi_root = get_fi_root()
        writer = PDDLWriter(problem, needs_requirements=True, rewrite_bool_assignments=True)
        runs_dir = _new_runs_dir()
        try:
            with tempfile.TemporaryDirectory(prefix="up_fi_") as tempdir:
                domain_file = os.path.join(tempdir, "domain.pddl")
                problem_file = os.path.join(tempdir, "problem.pddl")
                results_file = os.path.join(tempdir, "results.json")
                config_file = os.path.join(tempdir, "config.json")
                writer.write_domain(domain_file)
                writer.write_problem(problem_file)

                args = {
                    "planner": self._fi_planner,
                    "build": str(fi_root / "builds" / "release" / "bin"),
                    "domain": domain_file,
                    "problem": problem_file,
                    "results_file": results_file,
                    "symmetries": self._symmetries,
                    "reordering": self._reordering,
                    "suppress_planners_output": not self._verbose,
                    "overall_time_limit": timeout,
                }
                if self._upper_bound is not None:
                    args["upper_bound_on_number_of_plans"] = int(self._upper_bound)
                args.update(self._planner_args(oneshot))
                with open(config_file, "w") as f:
                    json.dump({"fi_root": str(fi_root), "runs_dir": runs_dir, "args": args}, f)

                env = dict(os.environ)
                env["PYTHONPATH"] = os.pathsep.join(
                    [str(fi_root)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
                env["PYTHONUNBUFFERED"] = "1"
                cmd = [sys.executable, "-B", str(Path(__file__).resolve().parent / "_runner.py"), config_file]

                start = time.time()
                killed, out, err, retval = _run(
                    cmd, tempdir, env, None if timeout is None else timeout + self._grace,
                    output_stream, self)
                elapsed = time.time() - start

                raw_plans = []
                if os.path.isfile(results_file) and os.path.getsize(results_file) > 0:
                    with open(results_file, encoding="utf-8") as f:
                        raw_plans = json.load(f).get("plans", [])
        finally:
            shutil.rmtree(runs_dir, ignore_errors=True)

        indexed = list(enumerate(raw_plans))
        if self._sort_plans_by_cost():
            indexed.sort(key=lambda p: (p[1].get("cost") is None, p[1].get("cost") or 0, p[0]))
        reader = PDDLReader(problem.environment)
        plans = [
            reader.parse_plan_string(
                problem, "\n".join("(%s)" % a for a in raw.get("actions", [])), writer.get_item_named)
            for _, raw in indexed
        ]

        timed_out = killed or (timeout is not None and elapsed >= timeout)
        logs = [LogMessage(LogLevel.INFO, out), LogMessage(LogLevel.ERROR, err)]
        # "no_more_plans": FI proved that the plans returned are all there are (within
        # the quality bound, if one was given).
        no_more_plans = _UNSOLVABLE_MARKER in out
        metrics = {"engine_internal_time": str(elapsed), "number_of_plans": str(len(plans)),
                   "no_more_plans": str(no_more_plans)}

        if plans:
            final = ResultStatus.TIMEOUT if (timed_out and not oneshot) else self._solved_status(problem)
        elif timed_out:
            final = ResultStatus.TIMEOUT
        elif no_more_plans:
            final = ResultStatus.UNSOLVABLE_PROVEN
        else:
            final = ResultStatus.INTERNAL_ERROR

        if not plans:
            return [PlanGenerationResult(final, None, engine_name=self.name, metrics=metrics, log_messages=logs)]
        results = [PlanGenerationResult(ResultStatus.INTERMEDIATE, p, engine_name=self.name) for p in plans[:-1]]
        results.append(PlanGenerationResult(final, plans[-1], engine_name=self.name,
                                            metrics=metrics, log_messages=logs))
        return results
