#!/usr/bin/python

import os
import signal
import subprocess
import sys

def get_script():
    """Get file name of main script."""
    return os.path.abspath(sys.argv[0])

def get_script_dir():
    """Get directory of main script.

    Usually a relative directory (depends on how it was called by the user.)"""
    return os.path.dirname(get_script())

def get_base_dir():
    """Assume that this script always lives in the base dir of the infrastructure."""
    return os.path.abspath(get_script_dir())

# Process (group) of the external planner that is currently running, so that
# it can be terminated if this driver is interrupted or runs out of time.
_active_process = None


def _popen_group_kwargs():
    """Start children in their own process group, so that a time-out also
    kills the grandchildren (the search binary started by fast-downward.py)."""
    if os.name == "posix":
        return {"start_new_session": True}
    return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}


def _terminate_process_group(process, grace_period=2.0):
    if process is None or process.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
        try:
            process.wait(timeout=grace_period)
            return
        except subprocess.TimeoutExpired:
            pass
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except (ProcessLookupError, PermissionError, OSError):
        pass


def terminate_active_process():
    _terminate_process_group(_active_process)


def install_signal_handlers():
    """Make sure that SIGTERM/SIGINT sent to the driver also stop the external planner."""
    def handler(signum, frame):
        terminate_active_process()
        sys.exit(128 + signum)

    for sig in (getattr(signal, "SIGTERM", None), getattr(signal, "SIGINT", None)):
        if sig is not None:
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                # Not in the main thread or not supported on this platform.
                pass


def make_call(command, time_limit, local_folder, enable_output=False):
    global _active_process
    sys.stdout.flush()
    if time_limit is not None and time_limit <= 0:
        raise subprocess.TimeoutExpired(command, 0, output=b"")

    process = subprocess.Popen(command, cwd=local_folder, stdout=subprocess.PIPE, **_popen_group_kwargs())
    _active_process = process
    try:
        try:
            output, _ = process.communicate(timeout=time_limit)
        except subprocess.TimeoutExpired:
            _terminate_process_group(process)
            output, _ = process.communicate()
            raise subprocess.TimeoutExpired(command, time_limit, output=output)
    finally:
        _active_process = None
        _terminate_process_group(process)

    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, command, output=output)

    if enable_output:
        print(output.decode())


class PlannerCall(object):
    def get_path(self):
        """Assume that this script always lives in the base dir of the infrastructure."""
        return os.path.abspath(get_script_dir())

    def get_callstring(self, **kwargs):
        return []

    def get_task_args(self, **kwargs):
        if "curr_task_name" in kwargs:
            return [ "{curr_task_name}".format(**kwargs) ]
        elif "sas_file" in kwargs and kwargs["sas_file"] is not None:
            return [ os.path.abspath("{sas_file}".format(**kwargs)) ]
        else:
            translator_options = ["--translate-options", "--case-sensitive", "--search-options"] if 'case_sensitive' in kwargs else []
            return ["--transform-task", "preprocess", os.path.abspath("{domain_file}".format(**kwargs)), os.path.abspath("{problem_file}".format(**kwargs))] + translator_options


class ReformulationPlannerCall(PlannerCall):
    def get_callstring(self, **kwargs):
        return [sys.executable, os.path.join(self.get_path(), 'fast-downward.py'), "--keep-sas-file"] + \
               (["--build", kwargs['build']] if 'build' in kwargs else []) + \
               ["{curr_task_name}".format(**kwargs), "--internal-previous-portfolio-plans", str("{num_previous_plans}".format(**kwargs))] + \
               self.planner_args(**kwargs)


class TopqReformulationPlannerCall(ReformulationPlannerCall):
    def planner_args(self, **kwargs):
        if "use_symmetries" in kwargs:
            return ["--symmetries",
              "sym=structural_symmetries(time_bound=0,search_symmetries=dks, \
               stabilize_initial_state=true, keep_operator_symmetries=true)",
               "--search", "forbid_iterative(reformulate = FORBID_MULTIPLE_PLAN_MULTISETS, \
               extend_plans_with_symmetry=sym, dump=false, change_operator_names=false, \
               number_of_plans_to_read={num_plans_to_read}, external_plans_path={external_plans_path})".format(**kwargs)]
        else:
            return ["--search", "forbid_iterative(reformulate = FORBID_MULTIPLE_PLAN_MULTISETS, \
               dump=false, change_operator_names=false, \
               number_of_plans_to_read={num_plans_to_read}, external_plans_path={external_plans_path})".format(**kwargs)]


class TopqSupersetReformulationPlannerCall(ReformulationPlannerCall):
    def planner_args(self, **kwargs):

        numplans = ""
        if "num_total_plans" in kwargs:
            numplans = "number_of_plans={num_total_plans}, ".format(**kwargs)

        if "use_symmetries" in kwargs:
            return ["--symmetries",
              "sym=structural_symmetries(time_bound=0,search_symmetries=dks, \
               stabilize_initial_state=true, keep_operator_symmetries=true)",
               "--search", "forbid_iterative(reformulate = FORBID_MULTIPLE_PLAN_SUPERSETS, \
               extend_plans_with_symmetry=sym, dump=false, change_operator_names=true, %s\
               number_of_plans_to_read={num_plans_to_read}, external_plans_path={external_plans_path})".format(**kwargs) % numplans]
        else:
            return ["--search", "forbid_iterative(reformulate = FORBID_MULTIPLE_PLAN_SUPERSETS, \
               dump=false, change_operator_names=true, %s \
               number_of_plans_to_read={num_plans_to_read}, external_plans_path={external_plans_path})".format(**kwargs) % numplans]



class TopqSuperMultisetReformulationPlannerCall(ReformulationPlannerCall):
    def planner_args(self, **kwargs):

        numplans = ""
        if "num_total_plans" in kwargs:
            numplans = "number_of_plans={num_total_plans}, ".format(**kwargs)

        if "use_symmetries" in kwargs:
            return ["--symmetries",
              "sym=structural_symmetries(time_bound=0,search_symmetries=dks, \
               stabilize_initial_state=true, keep_operator_symmetries=true)",
               "--search", "forbid_iterative(reformulate = FORBID_MULTIPLE_PLAN_SUPERMULTISETS, \
               extend_plans_with_symmetry=sym, dump=false, change_operator_names=true,  %s\
               number_of_plans_to_read={num_plans_to_read}, external_plans_path={external_plans_path})".format(**kwargs) % numplans]
        else:
            return ["--search", "forbid_iterative(reformulate = FORBID_MULTIPLE_PLAN_SUPERMULTISETS, \
               dump=false, change_operator_names=true,  %s \
               number_of_plans_to_read={num_plans_to_read}, external_plans_path={external_plans_path})".format(**kwargs) % numplans]


class DiverseReformulationPlannerCall(ReformulationPlannerCall):
    def planner_args(self, **kwargs):
        if "use_symmetries" in kwargs:
            return ["--symmetries",
                "sym=structural_symmetries(time_bound=0,search_symmetries=dks, \
                stabilize_initial_state=true, keep_operator_symmetries=true)",
                "--search", "forbid_iterative(reformulate = FORBID_SINGLE_PLAN_MULTISET, \
                extend_plans_with_symmetry=sym, dump=false, change_operator_names=false, number_of_plans={num_total_plans}, \
                number_of_plans_to_read={num_plans_to_read}, external_plans_path={external_plans_path})".format(**kwargs)]
        else:
            return ["--search", "forbid_iterative(reformulate = FORBID_SINGLE_PLAN_MULTISET, \
                dump=false, change_operator_names=false, number_of_plans={num_total_plans}, \
                number_of_plans_to_read={num_plans_to_read}, external_plans_path={external_plans_path})".format(**kwargs)]


class TopkReformulationPlannerCall(ReformulationPlannerCall):
    def planner_args(self, **kwargs):
        return ["--symmetries",
              "sym=structural_symmetries(time_bound=0,search_symmetries=dks, \
               stabilize_initial_state=true, keep_operator_symmetries=true)",
               "--search", "forbid_iterative(reformulate = FORBID_MULTIPLE_PLANS, \
               extend_plans_with_symmetry=sym,  reduce_plan_orders={reordering}, dump=false, \
               number_of_plans={num_total_plans},  change_operator_names=true,\
               external_plan_file={external_plan_file})".format(**kwargs)]


class BasePlannerCall(PlannerCall):
    def get_callstring(self, **kwargs):
        return [sys.executable, os.path.join(self.get_path(), 'fast-downward.py'), "--keep-sas-file"] + \
               (["--build", kwargs['build']] if 'build' in kwargs else []) + \
               self.get_task_args(**kwargs) + \
               ["--internal-previous-portfolio-plans", str("{num_previous_plans}".format(**kwargs))] + \
               self.planner_args(**kwargs)



class BaseCostOptimalPlannerCall(BasePlannerCall):
    def planner_args(self, **kwargs):
        bound_opt = "bound={cost_bound},".format(**kwargs) if "cost_bound" in kwargs else ""
        if "consistent" in kwargs and kwargs["consistent"]:
            return ["--symmetries",
                    "sym=structural_symmetries(time_bound=0,search_symmetries=oss, \
                    stabilize_initial_state=false, keep_operator_symmetries=false)",
                    "--search",
                    "astar(blind(),%s symmetries=sym,pruning=stubborn_sets_simple(min_required_pruning_ratio=0.01,expansions_before_checking_pruning_ratio=1000))" % bound_opt ]

        return ["--if-conditional-effects", "--evaluator", "h=celmcut()",
                "--if-no-conditional-effects", "--evaluator", "h=lmcut()",
                "--always", "--symmetries", "sym=structural_symmetries(time_bound=0,search_symmetries=oss, \
                    stabilize_initial_state=false, keep_operator_symmetries=false)",
                "--search",
                "astar(h,%s symmetries=sym,pruning=stubborn_sets_simple(min_required_pruning_ratio=0.01,expansions_before_checking_pruning_ratio=1000))" % bound_opt ]


class BaseSatisficingPlannerCall(BasePlannerCall):
    def planner_args(self, **kwargs):
        # LAMA first iteration
        return ["--evaluator",
                "hlm=lmcount(lm_factory=lm_reasonable_orders_hps(lm_rhw()),transform=adapt_costs(one),pref=false)",
                "--evaluator", "hff=ff(transform=adapt_costs(one))",
                "--search", """lazy_greedy([hff,hlm],preferred=[hff,hlm],
                               cost_type=one,reopen_closed=false)"""]
        
class ShortestOptimalPlannerCall(PlannerCall):
    # def get_path(self):
    #     path = os.getenv('SHORTEST_OPTIMAL_FAST_DOWNWARD_PLANNER_PATH')
    #     if not path:
    #         print("Environment variable SHORTEST_OPTIMAL_FAST_DOWNWARD_PLANNER_PATH has to be specified.")
    #         exit(1)
    #     return path

    def get_callstring(self, **kwargs):
        return [sys.executable, os.path.join(self.get_path(), 'fast-downward.py'), "--keep-sas-file"] + \
               (["--build", kwargs['build']] if 'build' in kwargs else []) + \
               self.get_task_args(**kwargs) + \
               ["--internal-previous-portfolio-plans", str("{num_previous_plans}".format(**kwargs))] + \
               self.planner_args(**kwargs)

    def planner_args(self, **kwargs):
        shortest = "shortest" in kwargs and kwargs["shortest"]
        bound_opt = "bound={cost_bound},".format(**kwargs) if "cost_bound" in kwargs else ""
        search_opt = "shortest_astar" if shortest else "astar"
        return [
        "--if-conditional-effects", "--evaluator", "h=celmcut()",
        "--if-no-conditional-effects", "--evaluator", "h=lmcut()",
        "--always", "--symmetries", "sym=structural_symmetries(time_bound=0,search_symmetries=oss, stabilize_initial_state=false)",
        "--if-unit-cost",
        "--search", "astar(h,%s symmetries=sym,pruning=stubborn_sets_simple(min_required_pruning_ratio=0.01,expansions_before_checking_pruning_ratio=1000))" % (bound_opt),
        "--if-non-unit-cost",
        "--search", "%s(h,%s symmetries=sym,pruning=stubborn_sets_simple(min_required_pruning_ratio=0.01,expansions_before_checking_pruning_ratio=1000))" % (search_opt, bound_opt),
        "--always"]


class CerberusPlannerCall(PlannerCall):
    # def get_path(self):
    #     path = os.getenv('DIVERSE_FAST_DOWNWARD_PLANNER_PATH')
    #     if not path:
    #         print("Environment variable DIVERSE_FAST_DOWNWARD_PLANNER_PATH has to be specified.")
    #         exit(1)
    #     return path

    def get_callstring(self, **kwargs):
        return [sys.executable, os.path.join(self.get_path(), 'fast-downward.py'), "--keep-sas-file"] + \
               (["--build", kwargs['build']] if 'build' in kwargs else []) + \
               self.get_task_args(**kwargs) + \
               ["--internal-previous-portfolio-plans", str("{num_previous_plans}".format(**kwargs))] + \
               self.planner_args(**kwargs)

    def planner_args(self, **kwargs):
        return self._get_cerberus_first(pref="true", dag="from_coloring")

    def _get_cerberus_first(self, **kwargs):
        return [
        "--if-unit-cost",
        "--evaluator",
        "hlm=lmcount(lm_reasonable_orders_hps(lm_rhw()),pref={pref})".format(**kwargs),
        "--evaluator", 
        "hrb=rb(dag={dag}, extract_plan=true)".format(**kwargs),
        "--evaluator", 
        "hn=novelty(eval=hrb, type=separate_both)",
        "--search", """lazy(open=alt([tiebreaking([hn, hrb]), single(hrb,pref_only=true), single(hlm), single(hlm,pref_only=true)], boost=1000),preferred=[hrb,hlm])""",
        "--if-non-unit-cost",
        "--evaluator",
        "hlm=lmcount(lm_reasonable_orders_hps(lm_rhw()),transform=adapt_costs(one),pref={pref})".format(**kwargs),
        "--evaluator", 
        "hrb=rb(dag={dag}, extract_plan=true, transform=adapt_costs(one))".format(**kwargs),
        "--evaluator", 
        "hn=novelty(eval=hrb, type=separate_both)",
        "--search", """lazy(open=alt([tiebreaking([hn, hrb]), single(hrb,pref_only=true), single(hlm), single(hlm,pref_only=true)], boost=1000), preferred=[hrb,hlm],
                                     cost_type=one,reopen_closed=false)""",
        "--always"]
        # Append --always to be on the safe side if we want to append
        # additional options later.



class AdditionalPlansPlannerCall(BasePlannerCall):
    def planner_args(self, **kwargs):
        if "use_symmetries" in kwargs:
            return ["--symmetries",
                "sym=structural_symmetries(time_bound=0,search_symmetries=dks, \
                stabilize_initial_state=true, keep_operator_symmetries=true)",
                "--search", "forbid_iterative(reformulate = NONE_FIND_ADDITIONAL_PLANS, \
                extend_plans_with_symmetry=sym, dump=false, \
                number_of_plans={num_total_plans}, external_plan_file={external_plan_file})".format(**kwargs)]
        else:
            return ["--search", "forbid_iterative(reformulate = NONE_FIND_ADDITIONAL_PLANS, \
                dump=false, number_of_plans={num_total_plans},\
                external_plan_file={external_plan_file})".format(**kwargs)]



class PlansToJsonPlannerCall(PlannerCall):
    def get_callstring(self, **kwargs):
        translator_options = ["--translate-options", "--case-sensitive", "--search-options"] if 'case_sensitive' in kwargs else []
        return [sys.executable, os.path.join(self.get_path(), 'fast-downward.py'), "--keep-sas-file"] + \
               (["--build", kwargs['build']] if 'build' in kwargs else []) + \
               [os.path.abspath("{domain_file}".format(**kwargs)), os.path.abspath("{problem_file}".format(**kwargs))] + \
               translator_options + self.planner_args(**kwargs)

    def planner_args(self, **kwargs):
        return ["--search", \
            "forbid_iterative(number_of_plans_to_read={num_plans}, external_plans_path={plans_path}, \
            dump_causal_links_json=false, dump_states_json=true, \
            json_file_to_dump={results_file})".format(**kwargs)]
