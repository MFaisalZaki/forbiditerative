# Unified Planning integration of the Forbid-Iterative (FI) planners

This package makes the [Forbid-Iterative (FI)](https://github.com/IBM/forbiditerative) planners
available in the [unified_planning library](https://github.com/aiplan4eu/unified-planning) by the
[AIPlan4EU project](https://www.aiplan4eu-project.eu/), in the same way as
[up-symk](https://github.com/aiplan4eu/up-symk) does for SymK. It works on Linux and macOS.

FI obtains multiple plans by iteratively reformulating the planning task to forbid the plans found
so far. It provides planners for top-k, top-quality and diverse planning.

## Installation

```bash
pip install git+https://github.com/MFaisalZaki/forbiditerative.git
```

or, from a checkout, `pip install .`.

Installing builds the planner: the build clones
[IBM/forbiditerative](https://github.com/IBM/forbiditerative) at a pinned commit (see
`FI_CHANGESET` in `up_fi/_custom_build.py`), compiles it and bundles the binaries and the FI
driver in the package. This needs `git`, `cmake`, `make` and a C++ compiler (`build-essential`
on Debian/Ubuntu, the Xcode command line tools and `brew install cmake` on macOS), and takes a
few minutes.

Build options (environment variables):

| Variable | Effect |
|---|---|
| `UP_FI_REPO`, `UP_FI_CHANGESET` | build another repository or commit |
| `UP_FI_SOURCE` | build from a local FI checkout instead of cloning |
| `UP_FI_REBUILD=1` | rebuild even if `up_fi/fi` already contains a build |

For an editable install, build the planner in place first:
`python up_fi/_custom_build.py && pip install -e .`

## Engines

| Engine | Factory name | Parameters | `solve` (one-shot) | `get_solutions` (anytime) |
|---|---|---|---|---|
| `FITopKPlanner` | `fi-topk` | `number_of_plans`, `quality_bound` | a cost-optimal plan | the `number_of_plans` cheapest plans, cheapest first; with a `quality_bound`, only those of cost at most `quality_bound` times the optimal cost |
| `FITopQPlanner` | `fi-topq` | `quality_bound`, `number_of_plans`, `variant` | a cost-optimal plan | all plans of cost at most `quality_bound` times the optimal cost |
| `FIDiversePlanner` | `fi-diverse` | `number_of_plans` | a plan | up to `number_of_plans` plans that differ as multisets of actions |

`FITopQPlanner` variants: `unordered` (default, one plan per multiset of actions), `subset`,
`submultiset`, `topk` (all plans, via top-k) and `unordered-topq` (all plans, via unordered
top-quality).

All engines also accept `symmetries` (default `True`), `reordering` (`NONE`,
`NEIGHBOURS_INTERFERE` or `NAIVE_ALL_DFS_NODUP`, the default), `upper_bound_on_number_of_plans`,
`timeout_grace_period` (seconds FI gets after `timeout` to report the plans found so far; default
5) and `verbose` (show the output of the underlying planners).

## Usage

```python
from unified_planning.io import PDDLReader
from unified_planning.shortcuts import AnytimePlanner, OneshotPlanner
import up_fi

problem = PDDLReader().parse_problem("domain.pddl", "problem.pddl")

# Use an engine directly
with up_fi.FITopKPlanner(number_of_plans=10) as planner:
    plans = planner.get_all_plans(problem, timeout=60)

# ... or through the UP factory
up_fi.register()
with OneshotPlanner(name="fi-topk") as planner:
    print(planner.solve(problem).plan)

with AnytimePlanner(name="fi-topq", params={"quality_bound": 1.2}) as planner:
    for result in planner.get_solutions(problem, timeout=60):
        print(result.status, result.plan)
```

The metrics of the last result include `no_more_plans`: `True` when FI proved that the plans
returned are all there are (within the quality bound, if one was given).

FI reports its plans when it terminates, so `get_solutions` yields them once the run is over:
every result except the last has status `INTERMEDIATE`, and the last one carries the final status.
If `timeout` expires, the plans found so far are returned and the final status is `TIMEOUT`.

FI writes intermediate files to `/tmp/up_fi_runs/<id>` (removed after each run). The search
component lower-cases its arguments, file paths included, so this directory must not contain
upper-case letters; set `UP_FI_RUNS_DIR` to use another lower-case location.

## Tests

```bash
pip install ".[test]"
pytest tests
```

## License and citing

GPLv3, like the FI planner. If you use FI, please cite the papers listed in the
[FI README](https://github.com/IBM/forbiditerative#citing).
