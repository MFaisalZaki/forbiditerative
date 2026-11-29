"""Runs one FI planner invocation; started by up_fi in a subprocess.

Usage: python _runner.py CONFIG.json

This is equivalent to ``python -m forbiditerative.plan ...`` of the bundled
(unmodified) FI planner, with a few runtime adjustments so that it behaves well
under a UP engine on Linux and macOS:

* the overall time limit is wall-clock time (FI uses CPU time of finished children),
* every external planner runs in its own process group that is killed as a whole on
  a time-out or when this process receives SIGTERM/SIGINT (FI's own call kills only
  the direct child, leaving the search binary running),
* the folder for intermediate files is given by up_fi (it must be lower case, as the
  search component lower-cases its arguments, including file paths),
* INFO logging goes to stdout.

This file must only depend on the standard library and the bundled FI code.
"""

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import time

_active = None


def _kill_group(process, grace_period=2.0):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=grace_period)
            return
        except subprocess.TimeoutExpired:
            pass
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def make_call(command, time_limit, local_folder, enable_output=False):
    """Drop-in replacement of forbiditerative.planner_call.make_call."""
    global _active
    sys.stdout.flush()
    if time_limit is not None and time_limit <= 0:
        raise subprocess.TimeoutExpired(command, 0, output=b"")
    process = subprocess.Popen(command, cwd=local_folder, stdout=subprocess.PIPE, start_new_session=True)
    _active = process
    try:
        try:
            output, _ = process.communicate(timeout=time_limit)
        except subprocess.TimeoutExpired:
            _kill_group(process)
            output, _ = process.communicate()
            logging.info("External planner ran out of time")
            raise subprocess.TimeoutExpired(command, time_limit, output=output)
    finally:
        _active = None
        _kill_group(process)
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, command, output=output)
    if enable_output:
        print(output.decode(errors="replace"))


def _on_signal(signum, frame):
    _kill_group(_active)
    sys.exit(128 + signum)


DEFAULT_ARGS = dict(
    overall_time_limit=None,
    overall_memory_limit=None,
    build=None,
    planner=None,
    domain=None,
    problem=None,
    sas_file=None,
    number_of_plans=None,
    quality_bound=None,
    symmetries=False,
    reordering="NAIVE_ALL_DFS_NODUP",
    keep_intermediate_tasks=False,
    conditional_effects=False,
    use_local_folder=True,
    clean_local_folder=True,
    plans_as_json=True,
    results_file="results.json",
    upper_bound_on_number_of_plans=1000000,
    suppress_planners_output=True,
    case_sensitive=False,
)


def main():
    with open(sys.argv[1]) as f:
        config = json.load(f)
    fi_root = config["fi_root"]
    runs_dir = config["runs_dir"]
    sys.path.insert(0, fi_root)
    # FI locates fast-downward.py relative to the main script.
    sys.argv = [os.path.join(fi_root, "forbiditerative", "plan.py")]

    logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s", stream=sys.stdout, force=True)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _on_signal)

    from forbiditerative import copy_plans, plan, planner_call
    from forbiditerative.iterative import planners

    plan.make_call = make_call
    planner_call.make_call = make_call
    copy_plans.make_call = make_call

    def create_local_folder(create_found_plans_dir=True):
        import uuid

        folder = os.path.join(runs_dir, uuid.uuid4().hex)
        os.makedirs(folder, exist_ok=True)
        if create_found_plans_dir:
            folder = os.path.join(folder, copy_plans.get_found_plans_dir())
            os.makedirs(folder, exist_ok=True)
        return folder

    copy_plans.create_local_folder = create_local_folder

    start = time.time()

    def get_remaining_time(self):
        if self._args.overall_time_limit is None:
            return None
        return float(self._args.overall_time_limit) - (time.time() - start)

    planners.Planner.get_remaining_time = get_remaining_time

    args = argparse.Namespace(**dict(DEFAULT_ARGS, **config["args"]))
    plan.validate_input(args)
    plan.find_plans(args)


if __name__ == "__main__":
    main()
