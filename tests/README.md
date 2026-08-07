# tests/

The tests implemented follow the strategy in
**[`../TESTING_PLAN.md`](../TESTING_PLAN.md)** (unit / integration / regression
categories, fixtures in `conftest.py`, `slow`-marked tests for larger sizes).

## Running

```bash
pip install -e ".[dev]"        # from the project root, once

pytest -m "not slow"           # fast subset (~30s): run this locally/on every push
pytest                         # everything, including slow tests (~2 min)
pytest tests/unit              # just unit tests
pytest -m regression           # just regression tests (golden seeds, known-bug guards)
```

## Layout

- `conftest.py` -- shared fixtures: `passenger_scenario`/`freight_scenario`
  (hand-built, not via `InstanceMaker`), `maker` (a seeded `InstanceMaker`),
  `dummy_journey_factory` (a minimal `[initial -> hub]` `BaseJourney`/
  `PassengerJourney`/`FreightJourney` for white-box route-mutation tests).
- `unit/` -- one file per class/concern in `core.py`/`network.py`/
  `instance.py`/`generator.py`.
- `integration/` -- cross-module tests through `InstanceMaker`'s public API,
  including `test_examples_run.py` (every `examples/` script, run as a
  subprocess), `test_benchmarks_run.py` (every `benchmarks/` script, run as a
  subprocess), and `test_plotting_smoke.py`.
- `regression/` -- `test_golden_seeds.py` (pinned snapshots + reproducibility),
  `test_known_bugs_stay_fixed.py` (one named test per bug found during
  development -- update this file, not just the code, whenever a new bug is
  fixed), `test_generation_performance_budget.py`, and
  `test_size_ranges_sufficiency.py` (a broader, `slow`-marked sweep).

See `TESTING_PLAN.md`'s _"Definition of Done"_ (Sec.7) before adding new
functionality: it should get a unit test, an integration test if reachable
through `InstanceMaker`, and -- for any bug fix -- a named regression test in
`test_known_bugs_stay_fixed.py`.
