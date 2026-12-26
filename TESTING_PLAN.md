# Testing plan

What is tested at which level, and what a change needs. How to run the tests is in
[`tests/README.md`](tests/README.md).

## Goals

- Wrong formulas, wrong units, and invalid data are found in the smallest possible part.
- Every generated instance is feasible, in every context and size.
- The same seed gives the same instance, in every release and on every operating system.
- A fixed bug does not come back.
- Everything shown in `examples/` works.

**Not tested:** how good the solutions of the built-in heuristic are (it is a simple
baseline), and what plots look like (only that they can be drawn).

## Levels

| Level | Purpose | Input | Runs |
|---|---|---|---|
| Unit | One class or function: formulas, limits, invalid values, saving and loading | Built by hand | Always |
| Integration | Whole instances through the public functions, all examples and benchmarks | Generated with fixed seeds | Always |
| Regression | Recorded results, fixed bugs, limits on time and memory, all sizes and contexts | Both | Always, large sizes nightly |

Every file has the marker of its level (`unit`, `integration`, or `regression`). Tests of
the largest sizes and of many maps also have the marker `slow`.

## Main risks

| Risk | Guard |
|---|---|
| A solution breaks a rule, but passes as feasible | The validator is tested against solutions that each break one rule. It does not trust the algorithm that made them. |
| Energy, time, or cost is wrong | Unit tests compare with calculations by hand and with published values. |
| A change alters existing instances without notice | Checksums of scenarios and maps are pinned to a version of the generator. |
| Results differ between operating systems | The tests run on Linux and Windows for every pull request, and regularly on macOS. |
| New defaults make some sizes infeasible | Every size is generated in every context with several seeds. |
| Generated towns do not look like real ones | Their streets are compared with the measures of real cities in `tests/data/`, on seeds that were not used to choose the settings. |

The rules that must always hold, each with the test that enforces it, are in
[`ARCHITECTURE.md`](ARCHITECTURE.md#rules-that-must-hold).

## Test data

- Scenarios built by hand, generated instances, and shared maps come from the helpers in
  `tests/conftest.py`.
- All random numbers have a fixed seed.
- Recorded results (`test_golden_seeds.py`, `test_generator_versions.py`) only change
  together with an intended change of the generator or the heuristic. Explain it in
  `CHANGELOG.md`.
- Tests write files only to temporary folders and need no network.

## CI

| When | What |
|---|---|
| Every pull request | Style, types, and all tests except the slow ones, on Linux (Python 3.11 and 3.12) and Windows |
| Every push to `main`, and nightly | Everything, on Linux |
| Several times a day | All tests except the slow ones on macOS, if `main` has changed |

## What a change needs

| Change | Tests |
|---|---|
| New formula, rule, or data class | A unit test, also for invalid values |
| New public feature | An integration test that checks its effect, and an example if users should know it |
| Bug fix | A test in `test_known_bugs_stay_fixed.py`, or next to related tests, that fails without the fix |
| New rule that must always hold | A test, and a row in `ARCHITECTURE.md` |
| Other instances or maps from the same seed | A new version in `recipe.py`, new recorded results, and a note in `CHANGELOG.md` |

Test behavior through public functions. Use private ones only for logic that cannot be
reached otherwise, such as the steps of the heuristic. A test's name says which behavior
holds, e.g., `test_depots_are_on_main_roads_in_suitable_zones`.
