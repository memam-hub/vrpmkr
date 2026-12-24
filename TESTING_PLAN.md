# vrpmkr Testing Plan

This document defines the test strategy for `vrpmkr` before implementation.
It exists so that unit, integration, and regression tests can be implemented
consistently, with clear ownership of what each category is responsible for
catching, and clear traceability back to the public API and to every
`examples/` script.

## 1. Goals and Non-Goals

**Goals**

- Catch data-model and validation bugs at the smallest possible unit (a single
  dataclass, a single energy-model formula, a single route-mutation method).
- Catch cross-module wiring bugs (core <-> network <-> instance <-> generator)
  that only manifest when a full instance is generated, solved, and validated.
- Catch silent regressions: behavior that used to work (or a bug that was
  already found and fixed once) breaking again as the code evolves.
- Guarantee that every capability shown in `examples/` keeps working, since
  those scripts are the project's advertised, user-facing surface.

**Non-Goals**

- This plan does not test heuristic *optimality* (e.g., "is the objective
  within X% of optimal?"). `ConstructiveHeuristic` is a constructive
  heuristic; tests check *feasibility* and *stability*, not solution quality
  against a lower bound.
- This plan does not include load/performance testing beyond basic generation
  -time budgets (see Sec.4.3.4); it is not a benchmarking suite.
- Visual correctness of plots is not asserted pixel-by-pixel; plotting tests
  only assert that plotting code runs without raising and produces a
  non-empty figure/file (see Sec.4.2.5).

## 2. Testing Philosophy

1. **Test behavior, not implementation.** Prefer asserting on public return
   values, raised exceptions, and `to_dict()`/`to_learning_features()` shapes
   over reaching into private (`_`-prefixed) internals. A handful of unit
   tests on `BaseJourney`/`PassengerJourney`/`FreightJourney`'s internal
   route-mutation methods are the deliberate exception (Sec.4.1.3), because
   that is where the most intricate, easy-to-silently-break logic lives.
2. **Determinism is a first-class property.** Because every instance is
   seed-reproducible, most tests should fix a seed and assert on exact or
   exactly-bounded outcomes rather than _"it didn't crash"_. Reproducibility
   itself is also directly tested (Sec.4.3.3).
3. **Every bug fixed becomes a regression test.** Two real bugs were already
   found and fixed during development (see Sec.4.3.2); both get a permanent,
   explicitly-named regression test so they cannot silently reappear. This
   pattern continues going forward: any bug fix lands with a regression test
   in the same change.
4. **Fast by default, slow behind a marker.** Unit tests must be
   millisecond-fast. Anything that calls `generate_one`/`generate_suite` at
   size `M` or above, or loops over many contexts/seeds, is marked `slow` (or
   `integration`/`regression`, which imply it) so contributors can run a fast
   subset locally and CI can run everything.

## 3. Tooling and Conventions

- **Framework:** `pytest` (+ `pytest-cov` for coverage). Already declared in
  `pyproject.toml` (`[project.optional-dependencies].dev`) and
  `requirements-dev.txt`.
- **Markers** (registered in `pyproject.toml`'s `[tool.pytest.ini_options]`):
  `unit`, `integration`, `regression`, `slow`. Every test file/module is
  tagged with at least one of the first three.
- **Directory layout** (mirrors `src/vrpmkr/`):

```
tests/
  ├── conftest.py                              # shared fixtures (see Sec.5)
  ├── unit/
  │   ├── test_core_agents.py
  │   ├── test_core_energy_models.py
  │   ├── test_core_load_charging_depot.py
  │   ├── test_core_requests.py
  │   ├── test_core_stations.py
  │   ├── test_generator_clustering.py
  │   ├── test_generator_sampling.py
  │   ├── test_instance_agent_journey.py
  │   ├── test_instance_context_and_spec.py
  │   ├── test_instance_feasibility_validation.py
  │   ├── test_instance_solution_nodes.py
  │   ├── test_instance_zero_cs_heuristic.py
  │   ├── test_network_container.py
  │   ├── test_network_driving_cycles.py
  │   └── test_registry.py
  ├── integration/
  │   ├── test_benchmarks_run.py
  │   ├── test_clustering_depot_independence.py
  │   ├── test_examples_run.py
  │   ├── test_generate_one_per_context.py
  │   ├── test_json_persistence.py
  │   ├── test_learning_features_export.py
  │   ├── test_multi_depot_and_fleet.py
  │   ├── test_plotting_smoke.py
  │   ├── test_pluggable_agents.py
  │   ├── test_driving_cycle_selection.py
  │   ├── test_suite_generation.py
  │   └── test_zero_stations.py
  └── regression/
      ├── test_generation_performance_budget.py
      ├── test_golden_seeds.py
      ├── test_known_bugs_stay_fixed.py
      └── test_size_ranges_sufficiency.py
```

- **Naming convention:** `test_<unit>_<behavior>[_<condition>]`, e.g.,
  `test_generate_one_vrpb_agents_start_empty`.
- **No network/filesystem dependency** beyond `tmp_path` (pytest's built-in
  temp-directory fixture) for anything that writes JSON/figures.

## 4. Test categories

### 4.1 Unit tests

Unit tests exercise one class or one function in isolation, with hand-built
inputs (not full generated scenarios). Target: **fast** (whole unit suite
under a few seconds).

#### 4.1.1 `core.py`

- **Requests** (`PassengerRequest`, `FreightRequest`, `BaseRequest`):
  - Valid construction succeeds; each `__post_init__` validation rule raises
    `ValueError` on invalid input (negative fields, `tw_early > tw_late`,
    `tw_pickup_late > tw_delivery_early`, a `FreightRequest` with both
    `load_pickup` and `load_delivery` equal to zero).
  - `service_time` property: `FreightRequest.service_time ==
    service_time_delivery + service_time_pickup`; `PassengerRequest`'s is a
    plain field.
  - `net_load_delta`, `is_pickup_only`, `is_delivery_only`, `is_mixed` for
    every combination of zero/non-zero `load_pickup`/`load_delivery`.
  - `to_dict()`/`BaseRequest.from_dict()` round-trip for both concrete
    classes, including correct dispatch by the `"kind"` key.
- **Agents** (`BaseAgent`, `PassengerAgent`, `FreightAgent`):
  - Default-preset field values match documented specs (e.g.
    `PassengerAgent()` capacity, battery; `FreightAgent()` capacity, battery).
  - `_default_load_model()`/`_default_discharge_model()` overrides apply
    correctly per subclass; `load_model_in`/`discharge_model_in` override
    them when explicitly given.
  - `depot_name` and `max_drive_time_h` are stored and serialized.
  - `to_dict()`/`BaseAgent.from_dict()` round-trip for both concrete classes
    (dispatch by `"kind"`), including nested `load_model`/`discharge_model`.
- **Energy models** (`EnergyConsumptionModel`, `EnergyChargingModel`):
  - `consumed_soc`/`travel_soc_drop`-style formulas against hand-computed
    values for at least one simple case (e.g., zero load, flat/no elevation)
    so the physics formula itself is pinned, not just "runs."
  - Charging-time calculation for a simple SoC delta.
- **`LoadCapacityModel`:**
  - `can_carry` returns `True`/`False` correctly across the full range,
    including the negative-load case (regression-relevant, see Sec.4.3.2)
    and boundary values exactly at `min_load`/`max_load`.
- **`ChargingStation`, `DepotNode`:** construction validation and
  `to_dict()`/`from_dict()` round-trip.

#### 4.1.2 `network.py`

- **`DrivingCycle`:**
  - Each preset (`urban()`, `cadc_freight()`, `constant()`) constructs
    without raising errors, and its anchors satisfy the model's own invariants
    (shares sum to 1 per anchor, distances strictly increasing, identical
    speed set across anchors).
  - `time_from_dist` is monotonically non-decreasing in distance for each
    preset.
  - `constant(speed_m_s)` produces exactly `distance / speed` (in minutes)
    for several distances, and rejects non-positive `speed_m_s`.
  - `to_dict()`/`from_dict()` round-trip preserves computed times exactly.
- **`NodeType`, `NodeName`:** name/index formatting helpers
  (`make_freight_name`, `make_request_names`, `make_final_name`, ...) and
  their inverse (`NodeName.index`) are consistent for a range of indices.
- **`Network`:**
  - `from_data` with a hand-built (agents, requests, stations, depots)
    produces the expected node count/types for both a `PassengerRequest`-only
    and a `FreightRequest`-only input (two nodes per passenger request vs.
    one per freight request), and `node_by_creator` returns a list for
    pickup/delivery creators vs. a single node for freight/initial/station
    /final creators.
  - Distance/time matrix values match direct Euclidean-distance +
    `DrivingCycle.time_from_dist` computation for a few node pairs.
  - `to_dict()`/`from_dict()` round-trip.

#### 4.1.3 Contexts, journeys, scenarios, and solutions

- **`ProblemContext` / `PROBLEM_CONTEXT_CONFIG`:** every context maps to a
  consistent config (request/agent class pair is one of the two valid
  pairings; `start_load`/`end_load` \in {"empty", "full"}; `stop_policy` is
  one of the four valid values, `"na"` iff the context is `DARP`).
- **`ScenarioSpec`:** `.name` formatting is stable and includes every
  discriminating field (context, size, index, type, arrival, timing, stress);
  changing any one field changes the name.
- **Solution node classes** (`BaseSolutionNode`/`InitialSolutionNode`/
  `RequestSolutionNode`/`StationSolutionNode`/`FinalSolutionNode`):
  `from_dict` dispatch table covers every `NodeType` (including
  `NodeType.freight` -> `RequestSolutionNode`), and `to_dict()`/`from_dict()`
  round-trips for each concrete class.
- **`BaseJourney`/`PassengerJourney`/`FreightJourney`** (built directly against
  a small, hand-constructed `ProblemScenario` fixture with 2-3 requests and 1-2
  charging stations, no `InstanceMaker` involved -- this is the category where
  white-box testing of _"private"_ methods is deliberately in scope, since it
  is the most intricate/fragile part of the codebase):
  - `insert_request` (passenger) and `insert_freight_stop` (freight) each:
    succeed and propagate times/SoC/load correctly on a feasible case; return
    `False` (without raising) on an infeasible case (SoC too low, capacity
    exceeded, `max_drive_time_h` exceeded); reject inserting a request name
    already present.
  - `insert_station`, `remove_request`, `remove_station`, `append`: same
    success/failure/idempotency checks.
  - `delay_start`: departing later than the current `t_dep` shifts the whole
    downstream schedule and is reflected in `max_drive_time_h` accounting;
    requesting an earlier time is a no-op (returns `True`, nothing changes).
  - `is_unused`, `is_valid`, `assigned_requests`, `visited_stations`, `route`,
    `nodes` reflect the current route accurately after a sequence of
    inserts/removals.
  - `to_dict()`/`from_dict()` round-trip for a journey containing at least
    one of each node type.
- **`ProblemScenario`:**
  - `travel_soc_drop_agent` dispatches to the passenger-mass-converting path
    for a `PassengerAgent` and the raw-kg path for a `FreightAgent`, given the
    same numeric `load_native`.
  - `validate_basic_feasibility` raises `ScenarioFeasibilityError` on an
    incompatible-capacity request and on an unreachable-from-start agent, for
    both a `PassengerRequest`-scenario and a `FreightRequest`-scenario built
    by hand; does not raise on a feasible hand-built scenario of each kind.
  - `to_dict()`/`from_dict()` round-trip (including nested agents, requests
    of a single kind, stations, depots, network).
- **`ProblemSolution`:**
  - `validate_solution_feasibility` (hand-built solution fixtures, not
    generated ones, so specific violations can be injected deterministically):
    raises on SoC below `soc_min`, on load exceeding `load_model` or negative
    load, on a time-window violation encoded incorrectly, and on exceeding
    `max_drive_time_h`. Does not raise on a correct hand-built solution.
  - `plotting._agent_soc_load_series` produces a freight-stop (`NodeType.freight`) step
    with the correct intermediate (post-delivery, pre-pickup) load value.

#### 4.1.4 `generator.py`

- **`InstanceMaker.sample_requests`** (called directly, not through
  `generate_one`): for each `stop_policy`, generated `FreightRequest`s all
  satisfy that policy's constraint (`pickup_only`/`delivery_only`/`mixed`
  produce exactly that per-request shape; `"any"` produces a mix and never
  makes the globally-earliest-scheduled stop `delivery_only`); passenger
  requests have internally consistent time windows
  (`tw_pickup_early <= tw_pickup_late <= tw_delivery_early <= tw_delivery_late`).
- **`InstanceMaker.sample_agents`:** with no `agent_pool`, produces one
  default-preset agent per depot, cycling round-robin as the fleet grows;
  with an `agent_pool`, cycles the given pool and assigns the corresponding
  `depot_name`/location; raises on a pool entry whose class doesn't match the
  context's `agent_cls`, and on a `depot_name` not present in the generated
  depots.
- **`InstanceMaker.sample_depots`:** produces exactly `n` depots for `n =
  1, 2, 5`.
- **`InstanceMaker._sample_counts`/`_validate_custom_counts`:** custom counts
  are required and validated when `size=ScenarioSize.CUSTOM`, and rejected
  (raises) when incomplete/inconsistent.

### 4.2 Integration tests

Integration tests go through the public entry point (`InstanceMaker`) and
exercise multiple modules together. This is also where **every
`examples/` capability gets a corresponding, always-run test** (not just a
manually-run script) -- see Sec.4.2.7.

#### 4.2.1 One generation + validation pass per `ProblemContext`

For each of `DARP`, `VRPPD`, `VRPB`, `VRPL`, `VRPMDP` (parametrized, one test
function, 5 cases): `generate_one` at a small size succeeds, and:

- the correct request/agent class is used (matches
  `PROBLEM_CONTEXT_CONFIG[context]`);
- `validate_solution_feasibility()` does not raise;
- for freight contexts, generated requests respect that context's
  `stop_policy`;
- for `VRPB`/`VRPL`, every agent's starting carried load matches
  `start_load` (`0` / capacity respectively).

#### 4.2.2 Multi-depot and custom fleets

- `nr_depots \in {1, 2, 4}`: every agent's `depot_name` is one of the generated
  depots, and its `location`/`node_idx` matches that depot's.
- A custom `agent_pool` mixing two distinct `FreightAgent` presets across two
  named depots (mirroring `examples/06_custom_fleet_and_depots.py`):
  agents are drawn from the pool round-robin and dispatched from the
  requested depot; validation passes.
- Invalid `agent_pool` (wrong agent class for the context, or an unknown
  `depot_name`) raises a clear `ValueError` before generation proceeds.

#### 4.2.3 Driving Cycle (Speed Profile) Selection

- Default profile is `urban()` for passenger contexts and `cadc_freight()` for
  freight contexts, when `driving_cycle` is not given (assert via the
  resulting `Network`'s travel times, not implementation internals).
- An explicit `driving_cycle=DrivingCycle.constant(v)` override is honored
  (every pairwise time equals `distance / v`).

#### 4.2.4 Suite generation

- `generate_suite` with a small `per_size` over 2 sizes for one context:
  returns one manifest row per scenario, `0` infeasible rows, and a written
  manifest file on disk; re-running with the same `base_seed` produces an
  identical manifest (except wall-clock-dependent fields like
  `generation_time_s`).
- Combination coverage: over enough scenarios, all four scenario-level
  dimensions (`type`, `arrival`, `timing`, `stress`) each appear at least
  once (guards the shuffled-combination-cycling logic).

#### 4.2.5 Plotting smoke tests

For one instance per context (small size), with a non-interactive backend and
`show=False, outfile=<tmp_path>`: `plot_network`, `plot_routes`,
`plot_timing`, `plot_soc`, `plot_load` (on `ProblemScenario`/`ProblemSolution`
as appropriate) each run without raising and produce a non-empty file. Also
covers, explicitly:

- `plot_timing`'s legend shows "Pickup TW"/"Delivery TW" for passenger
  contexts and "Stop TW" for freight contexts.
- `plot_load`'s y-axis tick count stays bounded (≤ ~10) for a freight
  (kg-scale) scenario (regression-relevant, see Sec.4.3.2).
- `plot_soc` does not raise when agents have different `soc_min` values
  (mixed-fleet case; regression-relevant, see Sec.4.3.2).

#### 4.2.6 JSON persistence and learning-features export

- `instance.to_json`/`ProblemInstance.from_json` round-trip preserves
  `scenario.spec.name` and `solution.solution_info.objective` exactly.
- `InstanceMaker.load_from_json` regenerates a scenario whose `spec.name` and
  objective match the original (reproduced from recorded parameters, not from
  the raw dump).
- `to_learning_features()`: output shape matches the request kind (passenger
  rows have `pickup_xy`/`delivery_xy`/`tw_pickup`/`tw_delivery`; freight rows
  have `stop_xy`/`load_pickup`/`load_delivery`/`tw`); every normalized
  coordinate/time/load value lies in `[0, ~1.05]`; `meta.normalization`
  contains the constants needed to denormalize.

#### 4.2.7 Examples run end to end

One test per script in `examples/`, run as a subprocess (`python
examples/<NR>_*.py`) with a non-interactive matplotlib backend and a `tmp_path`
-based working directory (or the script's own `output/` directory cleaned up
after), asserting exit code `0` and no unexpected stderr. This is the
direct enforcement mechanism for "the examples keep working," independent of
whichever finer-grained integration test also covers the same feature.

#### 4.2.8 Benchmarks run end to end

One test per script in `benchmarks/`, run as a subprocess (`python
benchmarks/*.py`) with a non-interactive matplotlib backend and a `tmp_path`
-based working directory (or the script's own `output/` directory cleaned up
after), asserting exit code `0` and no unexpected stderr. This is the
direct enforcement mechanism for "the benchmarks keep working," independent of
whichever finer-grained integration test also covers the same feature.

### 4.3 Regression tests

#### 4.3.1 Golden-seed snapshots

For a small, fixed matrix of (context, size, seed) combinations (e.g., one
combination per context at size `XS` and one at size `S`), pin and assert:
`nr_agents`, `nr_requests`, `solution_info.objective` (exact or within a tiny
float tolerance), and `solution_info.status`. These values are recorded once
and only intentionally updated (*with a changelog note explaining why*) when a
deliberate behavior change justifies it -- an unexplained diff here is by
definition a regression.

#### 4.3.2 Known-bug guards

Each bug found and fixed during development gets a permanently-named test
that reconstructs the exact failure condition; for example:

- `test_agent_delays_departure_instead_of_clocking_in_at_zero`: an agent
  whose first assigned stop's earliest time window is well past `t=0` must
  have its `max_drive_time_h` budget measured from its actual (delayed)
  departure, not from `t=0` -- guards the `BaseJourney._delay_start` fix.
  Concretely: build a scenario (any freight or passenger context) where the
  only request's earliest time window starts near, but within, the
  `max_drive_time_h` boundary if measured from `t=0`, and assert generation
  still succeeds.
- `test_large_size_darp_generation_succeeds_within_max_drive_time`: a
  regression at the integration level -- `ScenarioSize.L` (or larger) `DARP`
  generation, whose request arrivals span multiple hours, must still succeed
  within the default `max_attempts`, guarding against the
  `max_agents`-range-too-small-for-the-8h-cap failure mode.

#### 4.3.3 Reproducibility

- Calling `generate_one` twice with the same seed and parameters (fresh
  `InstanceMaker` instances) produces byte-identical `to_dict()` output for
  both scenario and solution.
- Calling `generate_suite` twice with the same `base_seed` produces an
  identical manifest (excluding wall-clock fields).
- `to_json` -> `from_json` -> `to_json` again produces an identical second
  JSON string (serialization is consistent).

#### 4.3.4 Generation-time budget

For each `ScenarioSize` tier (at least `XS` through `L`; `XL`/`XXL` may be
`slow`-marked and run less frequently), `generate_one` for a representative
context completes within a documented wall-clock budget (generous, e.g.,
5-10x observed local time, to avoid CI flakiness) -- not a precise benchmark,
but a tripwire against a change that silently makes the constructive heuristic
pathologically slow (e.g., reintroducing excessive fleet-growth retries).

#### 4.3.5 `size_ranges` sufficiency sweep

A broader (marked `slow`, run nightly rather than on every push) sweep: for
every `(ScenarioSize, ProblemContext)` pair and a handful of seeds each,
`generate_one` succeeds (does not raise `InstanceGenerationError`) within the
default `max_attempts`. This directly guards against the class of bug where a
new constraint (like `max_drive_time_h`) or modifying request/agent defaults
quietly makes some size/context combination infeasible for most seeds.

## 5. Fixtures and test data strategy

- **Unit-level fixtures** (`tests/conftest.py`): small, hand-built objects
  with no randomness -- e.g., a 2-request, 1-station, 1-depot
  `PassengerRequest` `ProblemScenario` and its `FreightRequest` counterpart,
  built directly from `core`/`network`/`instance` constructors (not via
  `InstanceMaker`). These give unit tests full control to construct
  deliberately-infeasible states (negative loads, exceeded time windows) that
  would be hard or impossible to coax out of the generator.
- **Integration-level fixtures:** thin wrappers around
  `InstanceMaker(seed=<fixed>).generate_one(...)`, parametrized by
  `ProblemContext`, at `ScenarioSize.XS`/`S` for speed.
- **Regression-level fixtures:** the golden-seed matrix (Sec.4.3.1) is defined
  once, in one place (e.g., `tests/regression/_golden_seeds.py`), so the same
  (context, size, seed) tuples are trivially reusable and the recorded
  expected values live next to them.
- All filesystem-writing tests use pytest's `tmp_path`; none write into the
  repository itself. Plotting tests set a non-interactive matplotlib backend
  (`matplotlib.use("Agg")`) at session scope via `conftest.py`.

## 6. CI strategy

- **On every push/PR:** `unit` + `integration` (excluding anything marked
  `slow`). Should complete in well under a minute.
- **Nightly / pre-release:** full suite including `regression` and `slow`
  -marked tests (the `size_ranges` sufficiency sweep, `XL`/`XXL` generation).
- Coverage is measured (`pytest-cov`) and reported, but coverage percentage is
  a secondary signal here -- the category checklist in Sec.4 is the primary
  _"Definition of Done"_ for test coverage, since an artificially high
  percentage would not necessarily mean better code/testing plan.

## 7. Definition of Done (DoD) for this plan

New functionality is considered adequately tested when:

1. It has at least one unit test: if it introduces new validation logic,
   formulas, or data-model behavior.
2. It has at least one integration test: if it is reachable through
   `InstanceMaker`'s public API or changes cross-module behavior.
3. If it is demonstrated in `examples/`, the corresponding example continues
   to pass its "runs end to end" test (Sec.4.2.7), and the feature it
   demonstrates has an explicit assertion somewhere in Sec.4.2 (not just "the
   example didn't crash").
4. Any bug fix adds a named regression test per Sec.4.3.2's pattern.
