# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.4.0] - 2026-12-27

Almost every seed gives a different instance than in 0.3.0, and older instance files no
longer load.

### Added

**Streets**
- `StreetMap`: with `generate_one(..., streets=...)`, all locations are on the streets of a
  map, and every agent takes the fastest route for its driving cycle and top speed. Speed
  limits, one-way streets, and highways without stops are supported.
- `TownStyle`: generated maps of a grid city, an old town, or a small town with villages.
  All spatial types work on them.
- Land use (`LandUse`): it decides where requests, depots, and stations are.
- `scripts/collect_reference_data.py`, `measure_streets.py`, and `screen_places.py` collect
  and measure real places in OpenStreetMap, with which the generated towns are compared.

**Algorithms and limits**
- `SolutionAlgorithm` and `ProblemInstance.solve_with()` run your own algorithm.
- Routes can be built and changed by name: `ProblemSolution.from_routes()`,
  `BaseJourney.from_route()`, `insert_request()`, `insert_station()`, `remove_request()`,
  `remove_station()`, `copy()`, `is_feasible`, and `Network.station_copies()`.
- `ScenarioLimits`: maximum delay and ride time. `max_delay_min=0.0` gives hard time
  windows.
- `objective_costs` in `generate_one()` and `generate_suite()`: penalties for delays and
  waiting.
- `ScenarioLimits.allows_charging_with_passengers`: by default, no station is visited with
  passengers on board.
- The time windows of the pickup and delivery of a `PassengerRequest` may overlap.
- `clustered_ends`: whether the pickups or the deliveries of clustered rides are in the
  clusters. Suites have both equally often.
- `BaseAgent.max_cost`: optional limit on the cost of an agent.
- `BaseAgent.can_use_station()`.
- Problems without energy: `EnergyConsumptionModel.none()` for the agents, and
  `station_pool=[]` for instances without stations.

**Files**
- `ProblemInstance.to_json(path, map_file=...)` saves the street map to a file of its own,
  and `StreetMap.to_json()` and `from_json()` save and load a map.
- `load_evrptw()` and `save_evrptw()` for files in the format of Schneider et al. (2014),
  with `LinearFreightAgent`, `DepotNode.closing_time`, and `ScenarioSpec.label`.
- `ProblemInstance.recipe()` and `InstanceMaker.from_recipe()`: a small file from which the
  same instance is generated again. `generate_suite()` saves one next to each instance.
- The scenario generator and the map generator have their own version numbers, which are
  stored in instances and recipes.
- `to_learning_features()` contains distances and travel times.

**Settings**
- `TrafficLevel`: dense (default) or light traffic.
- `BaseAgent.max_speed_km_h`: top speed, 80 km/h for `FreightAgent`.
- `InstanceMaker.initial_charge`: range of the initial charge of default agents.
- `InstanceMaker.freight_window_share`: share of freight stops with a time window.

**Development**
- `ARCHITECTURE.md`, partly generated from the code, and `AGENTS.md`.
- Type checks with `mypy`, formatting with `ruff`, and tests on Windows and macOS.

### Changed

**Instances**
- **BREAKING:** Requests follow public instances (Solomon 1987, Cordeau 2006). All of them
  fit into a working day of 8 h (passengers) or 10 h (freight). Freight windows are
  30-240 min wide, and 75% of the freight stops have one. Passengers take 1 min to board
  or leave.
- **BREAKING:** DARP instances allow at most 15 min of delay and a ride time of 2.5 times
  the direct trip.
- **BREAKING:** `DrivingCycle.wltc()` replaces `cadc_urban()` and `cadc_freight()`, and is
  the default for all agents. A `DrivingCycle` consists of phases with shares of the time,
  including standing still. `signature()` is removed.
- **BREAKING:** Removed `ScenarioStress` and every `stress` argument. All instances are
  generated the way `NORMAL` ones were, and names no longer end in `_N` or `_S`.
  `generate_suite()` covers 12 combinations per size.
- **BREAKING:** New sizes: from 5 requests (XS) to 400 rides or 600-1,000 freight stops
  (XXL). L has up to 100 requests and 20 stations. Every size has at least one station, and
  allows fleets that are large enough for the first attempt.
- With an `agent_pool`, the time windows suit its slowest agent.
- Without a street map, more than 25 locations are less than 500 m apart, so that clusters
  stay visible and all of them fit.
- The first request of the day opens only once an agent can have reached it.
- Locations are rounded to 1 mm, so that every operating system gives the same instance.

**Solutions**
- **BREAKING:** The validator also rejects routes that do not start at the agent and end at
  its depot, start with the wrong SoC, skip service or charging time, report too little
  delay or waiting, never deliver a passenger, or visit a station copy twice.
- The built-in heuristic tries every reachable station before a request, and also charges
  after it. It solves all 92 instances of Schneider et al. (2014), instead of 39.
- Freight agents that both deliver and pick up (`VRPMDP`, `VRPPD`) leave the depot with
  the goods for all of their stops, not only for the first one. Instances with 50 mixed
  stops need 2-3 agents instead of up to 45.
- If visits are late, the fleet grows as long as this lowers the total cost. Before, the
  smallest feasible fleet was used even if the penalties for delays cost more than another
  agent.
- A passenger is picked up later instead of waiting on board for too long.
- Requests with equal opening times are served in the order in which they were generated.
- `SolutionInfo.solver_name` is empty by default.

**Plots**
- All plots use the same colors and markers, which are set in one place (`vrpmkr.style`).
  Shapes stand for what happens at a place: pickup, delivery, both, station, or depot.
  Colors stand for vehicles, also for the stops that they serve.
- Markers shrink with many locations. Only instances with up to 15 requests have numbers,
  unless you set `numbers`.
- Legends are on the right of the plots, maps keep their proportions, and font settings of
  other plots do not change.
- The timing plot shows the time windows of freight stops in the rows of their stops.
  Before, they could be in the row of another stop. Stops without a time window have a thin
  line.

**Maps**
- **BREAKING:** Maps without streets go from (0, 0) to (10,000, 10,000), like those with
  streets. Before, they started at (10,000, 10,000).

**Suites**
- **BREAKING:** All instances of a suite share one map, saved as `map.json`, or one per
  size with `map_per_size=True`.
- **BREAKING:** A suite has one recipe, `suite.recipe.json`, instead of one per instance.
  `InstanceMaker.suite_from_recipe()` generates all files again.
- **BREAKING:** The manifest holds file names instead of paths.
- `custom_counts` works in `generate_suite()`. Before, the size `CUSTOM` was left out.

**Names**
- **BREAKING:** Shorter names of generated scenarios, e.g., `RRP_M_07_RIT` instead of
  `EMG_DARP_M_007_R_I_T`. See the table in the guide.
- **BREAKING:** `max_shift_h` replaces `max_drive_time_h`, as it includes waiting and
  charging.
- **BREAKING:** `InstanceMaker.from_recipe()` replaces `generate_from_json_seed()`, which
  silently ignored several settings.
- **BREAKING:** `ConstructiveHeuristic().solve(scenario)` replaces
  `ProblemSolution.build_feasible_solution()`.
- **BREAKING:** `Network.dist()` and `Network.time()` replace `ProblemScenario.trip_dist`
  and `trip_time`, as distances can differ between agents.
- **BREAKING:** `Network.from_data()` does not take `request_kind`.
- **BREAKING:** `instance.py` is split into `spec.py`, `scenario.py`, `journey.py`,
  `solution.py`, `validation.py`, `plotting.py`, and `solvers/`. All names can still be
  imported from `vrpmkr`.

### Fixed
- Without a street map, no instance could have more than 9 stations or depots. They now
  move closer together if necessary, so that up to 100 fit.
- **BREAKING:** A visit is late only if its service *starts* after the time window closes.
  Before, service had to *end* by then.
- `compatible_station_kinds` was stored but ignored. Saved solutions that visit an
  incompatible station no longer load.
- The heuristic kept a charging stop that did not help.
- `generate_one(driving_cycle=...)` had no effect on the default agents of freight contexts.
- Agents from an `agent_pool` lost the `soc_beg` of their template.
- Instances whose agents have their own `driving_cycle` could not be loaded.
- Routes with a negative SoC or load raised `ValueError`. They are now reported as
  infeasible.
- `examples/12_pyvrp_roundtrip.py` assigned every PyVRP stop to the wrong request. It
  requires `pyvrp>=0.14`.

## [0.3.0] - 2026-12-03

### Changed
- **BREAKING:** Renamed the project from `evrpgen` to `vrpmkr` to avoid confusion
  with an existing software package with a similar name. `import evrpgen` is now
  `import vrpmkr`.

## [0.2.2] - 2026-08-22

### Fixed
- Fixed the golden seed tests in `tests/regression/test_golden_seeds.py` after
  _updating_ the delay time calculation broke the tests (objective value changed).
  This note is added as per [TESTING_PLAN.md](TESTING_PLAN.md) - Sec.4.3.1 and for
  future reference: Do Not work on vacations.

## [0.2.1] - 2026-08-22

### Fixed
- Documentation inconsistency regarding the maximum range for `HEAVY` DARP-like
  request loads (70\% -> 90\%). Updated tests accordingly.
- Updated zenodo DOI with release v0.2.0.
- Fixed a visual bug in [TESTING_PLAN.md](TESTING_PLAN.md)
- Amended missing info in readme files regarding examples/benchmarks
  (non-functional changes).
- `src/evrpgen/instance.py` a bug in calculating delay time at request (client) nodes.
- `examples/12_pyvrp_roundtrip.py` updated the example to match the new syntax of
  pyvrp v0.14.0 - 2026-08-20


## [0.2.0] - 2026-08-07

**Added documentation and benchmarking.** Contains the following:

- Fixed a _ruff_ bug in network.py.
- Changed the color scheme of generated agent routes for better visibility.
- Split the root [README](README.md) file into two: [README](README.md) and
[GUIDE](GUIDE.md) to declutter and add useful screenshots.
- Added a directory for [benchmarks](benchmarks) with useful analytics.
Now hosts the deprecated example (13_cluster_generation), as part of a wider
data analysis and benchmarking container.

## [0.1.0] - 2026-08-06

**Initial alpha release.** First public release.
