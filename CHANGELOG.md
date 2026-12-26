# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `scripts/screen_places.py` finds European towns, cities, and districts with a street
  grid in regional extracts of OpenStreetMap.
- `TownStyle.ring_reach_m`: how far from the central square the streets run in rings.
- `TownStyle.around_share`: chance that the main roads of a small town pass around its
  center instead of through it. They do in half of the maps, and in four of the seven real
  small towns.
- `scripts/measure_streets.py` measures how much streets follow rings around the center
  (`rings_main` and `rings_other`). In the old town and the small town, they do about as
  much as in real towns. All maps change (version 10).
- One-way main roads and collectors: `TownStyle.one_way_main_share` and
  `one_way_collector_share`. The old town has 33% and 32%, as measured in Vienna, Munich,
  Paris, and Rome. Its trips are now as long as in these cities. It has 10% instead of 15%
  collectors. Its maps change (version 9).
- `scripts/measure_streets.py` measures one-way and divided roads. It only counts two
  one-way roads as one divided road if they have the same name or number, or if
  OpenStreetMap says so.
- `TownStyle.quarter_m`: quarters that are linked by few side streets.
- `StreetMap.area`: the edges of the map. By default, they are the outermost crossings.
- Collector streets (`RoadClass.COLLECTOR`) in the grid city and the old town: side streets
  that gather the traffic of others and lead to a main road. They have a share of 15% in
  the length of the streets and a limit of 30 km/h (`TownStyle.collector_share` and
  `collector_limit_km_h`). Both are first assumptions. The maps of these two styles change
  (version 6).
- `TownStyle.block_aspect`: length of a block relative to its width.
- `scripts/measure_reference_cities.py` measures the streets of real cities with
  OpenStreetMap data. The results are the targets for the generated towns.
- `scripts/collect_reference_data.py` collects the streets and land cover of real places,
  and `scripts/measure_streets.py` measures them and generated towns in the same way:
  connectivity, layout, blocks, kinds of roads, and detours of trips. The results for 20
  places are in `tests/data/street_measures.csv`.
- Land use: every block of a generated town is residential, mixed, commercial, industrial,
  public, open space, or farmland (`LandUse`, `Street.left`, `Street.right`,
  `StreetMap.blocks()`). It decides where rides start and end, where freight is picked up
  and delivered, and where depots and charging stations are. Stations can also be at
  highway junctions.
- Plots show the land use, and the legend is next to the map.
- Generated towns: with `streets=TownStyle.grid_city()`, `old_town()`, or `small_town()`,
  every instance gets its own street map from its seed. `TownStyle.make_map()` returns a map
  for several instances. The generator of the maps has its own version. See
  `examples/16_generated_towns.py`.
- All spatial types work on street maps. Requests follow the demand of the streets, the new
  `Street.demand`, and depots and stations are on main roads.
- `Street.bends`: streets do not have to be straight.
- `TrafficLevel` (`traffic=` in `generate_one()` and `generate_suite()`): dense by default.
  In light traffic, agents use the next faster phase of their driving cycle.
- `max_speed_km_h` also caps straight-line trips. `FreightAgent` drives at most 80 km/h by
  default.
- Street maps: with `generate_one(..., streets=StreetMap(...))`, all locations are on the
  streets of a given map, and every agent takes the fastest route for its driving cycle
  and its own top speed, the new `BaseAgent.max_speed_km_h`. Speed limits, one-way streets, and highways without
  stops are supported. See `examples/15_street_routes.py`.
- `to_learning_features()` contains distances and travel times (`trips`, `trip_nodes`),
  as they cannot be derived from coordinates on a street map.
- Recipes: `ProblemInstance.recipe()` returns a small file with the seed, all arguments,
  and the settings of the maker, and `InstanceMaker.from_recipe()` recreates the instance
  from it. A checksum verifies the result. `generate_suite()` saves a recipe next to each
  instance.
- A version number of the scenario generator, separate from the vrpmkr version. It is
  stored in every instance and recipe.
- Tests on Windows and macOS in CI.
- `InstanceMaker.initial_charge`: range of the initial charge of default agents, 80-100%
  by default. Lower values make charging common.
- Import and export of E-VRPTW files in the format of Schneider et al. (2014):
  `load_evrptw()` and `save_evrptw()`. See `examples/14_evrptw_files.py`.
- `LinearFreightAgent`, whose energy use depends only on the distance;
  `DepotNode.closing_time`, a hard limit for returning to the depot; and
  `ScenarioLimits.allows_consecutive_stations`.
- `ScenarioSpec.label` names imported scenarios, whose generation settings are `None`.
- Hard limits per scenario (`ScenarioLimits`): maximum delay and passenger ride time.
  `ScenarioLimits(max_delay_min=0.0)` gives hard time windows. Pass them as `limits=` to
  `generate_one()` and `generate_suite()`.
- `BaseAgent.max_cost`: optional limit on dispatch, operation, and charging costs.
- Pluggable solution algorithms: subclass `SolutionAlgorithm` and run it with
  `ProblemInstance.solve_with()`. See `examples/13_custom_algorithm.py`.
- Routes can be built and changed by name: `ProblemSolution.from_routes()`,
  `BaseJourney.from_route()`, `insert_request()`, `insert_station()`,
  `remove_request()`, `remove_station()`, `copy()`, `is_feasible`, and
  `Network.station_copies()`.
- `ARCHITECTURE.md`, with sections generated from the code by
  `scripts/update_architecture.py` and checked in CI, and `AGENTS.md`.
- `mypy` type checking of `src/vrpmkr`, enforced in CI.
- `BaseAgent.can_use_station()`.
- Typed lookups `Network.single_node()`, `Network.pickup_delivery_nodes()`,
  `ProblemScenario.passenger_request()`, and `ProblemScenario.freight_request()`.

### Changed
- **BREAKING:** `TownStyle.small_town()` is closer to seven real small towns: it is smaller,
  has shorter streets, quarters, more dead ends, and fewer main roads (no ring road).
  Trips in the town are about 1.6 times as long as a straight line instead of 1.4 times.
  All generated maps change (version 7).
- **BREAKING:** The side streets of `TownStyle.grid_city()` have a speed limit of 30 instead
  of 50 km/h, like those of the other styles.
- **BREAKING:** `TownStyle.small_town()` has no highway by default. Set `has_highway=True` to
  add one. It now has a separate road for each direction, and only ramps lead to it (the
  new `RoadClass.RAMP` and `TownStyle.ramp_limit_km_h`). It was a single road before that
  met country roads at ordinary crossings, where vehicles could also turn around. All
  generated maps change (version 4).
- Generated towns have as many crossings per km² as real cities, about half as many as
  before: blocks are longer than wide, parks have no side streets, and industry has few.
  All generated maps change (version 3), and files with maps are smaller.
- **BREAKING:** Generated maps, and instances on street maps, change. Instances without a
  street map are unchanged. Files with a street map from before do not load.
- Two villages of a small town are always far apart, so that long rides are possible.
- Plots no longer change the font settings of matplotlib for other plots.
- Locations on street maps change, and with them the pinned checksum of an instance on a
  street map. Instances without a street map are unchanged.
- Instances with a street map are saved as JSON without line breaks, as they are large.
- **BREAKING:** `DrivingCycle.wltc()` (WLTC, class 3b) replaces `cadc_urban()` and
  `cadc_freight()`, whose speeds were tuned by hand. It is the default for all agents, and
  also applies on street maps. City trips are faster than before, so DARP instances need
  fewer agents (4.3 instead of 5.7 on average in a test with sizes M and L). All instances
  change, and with them the four golden seeds for DARP.
- **BREAKING:** `DrivingCycle` consists of phases with shares of the time, including
  standing still, instead of shares of the distance. It is immutable and hashable, and
  `signature()` is removed. Older files and recipes no longer load.
- **BREAKING:** Removed `ProblemScenario.trip_dist` and `trip_time`. Use `Network.dist()`
  and `Network.time()` with the name of the agent, as distances can now differ between
  agents.
- With an `agent_pool`, time windows suit its slowest agent. They followed the default
  driving cycle before, even if no agent of the pool used it. Other instances are
  unchanged.
- **BREAKING:** `InstanceMaker.from_recipe()` replaces `generate_from_json_seed()`, which
  silently ignored `agent_pool`, `station_pool`, `driving_cycle`, and `size_ranges`.
- Sampled locations are rounded to 1 mm instead of 1 m, so that the same recipe gives the
  same instance on every operating system. All instances change slightly: the ten golden
  seeds keep their fleets, and their objectives change by less than 0.01.
- **BREAKING:** Removed `ScenarioStress` and every `stress` argument. All scenarios are now
  generated the way `NORMAL` ones were. `STRESS` also enlarged the map and moved
  clusters away from the depots; there is no replacement for this. Instance names no
  longer end in `_N` or `_S`, and `generate_suite()` covers 12 combinations per size
  with other seeds.
- Larger fleets are allowed for sizes XS to M, and for L in DARP (`max_agents` in
  `InstanceMaker.size_ranges`). The old limits rejected many instances, most of all in
  DARP with hard time windows, where size M needed 29 attempts on average and now needs
  2.4. The same seed gives different instances for these sizes, so nine golden seeds
  changed.
- The constructive heuristic tries every reachable station before a request, smallest
  detour first, instead of only the nearest one. If this fails, it also charges after the
  request. It now solves all 92 instances of Schneider et al. (2014), instead of 39.
- **BREAKING:** DARP instances now allow at most 15 min of delay and a ride time of 2.5
  times the direct trip by default, so they need larger fleets.
- **BREAKING:** `max_drive_time_h` is renamed to `max_shift_h`, as it includes waiting and
  charging.
- **BREAKING:** Instance files must contain `limits`; older files no longer load.
- The first request of the day opens only once an agent can have reached it.
- A passenger is picked up later, within the pickup window, instead of waiting on board
  for longer than the ride-time limit allows.
- **BREAKING:** Request sampling is calibrated against public instances (Solomon 1987,
  Cordeau 2006), so almost every seed gives a different instance, and nine of the ten
  golden objectives changed:
  - All requests fit into a fixed working day (8 h passenger, 10 h freight). Before, each
    request started 10-40 min after the previous one, so large instances spanned more
    than a day and needed very large fleets.
  - Freight windows are 30-60 min (TIGHT) or 60-240 min (LOOSE) wide, and about 75% of
    the stops have one (`InstanceMaker.freight_window_share`).
  - Passenger service takes 1 min per passenger.
- The constructive heuristic serves requests with equal opening times in the order in
  which they were generated.
- **BREAKING:** The solution validator now also rejects routes that do not start at the
  agent and end at its depot, start with the wrong SoC, skip service or charging time,
  report too little delay or waiting, never deliver a passenger request, or visit a
  station copy twice.
- `SolutionInfo.solver_name` is empty by default instead of `"Constructive"`.
- **BREAKING:** Split `instance.py` into `spec.py`, `scenario.py`, `journey.py`,
  `solution.py`, `validation.py`, `plotting.py`, and `solvers/`. Names are still
  importable from `vrpmkr`; `ProblemSolution.build_feasible_solution()` is replaced by
  `ConstructiveHeuristic().solve(scenario)`. Generated instances are unchanged.
- Applied `ruff format` to the whole codebase and enforce it in CI (ruff is
  pinned to one minor version so that its style cannot change unannounced).
- **BREAKING:** `Network.from_data()` no longer takes `request_kind`; it is read from
  the requests. `DrivingCycle(anchors=None)` is no longer accepted; omit `anchors` to
  get the default urban cycle.

### Fixed
- Generating a map failed if a dead end was cut exactly at a bend of its street.
- Main roads of the old town ran across its central square, or next to each other for more
  than 300 m.
- Industry could be next to the central square of a small town.
- **BREAKING:** `TownStyle.one_way_share` only had an effect in the center of the old town.
  Now it applies to all side streets, and the old town has a share of 0.7, as measured in
  four real cities. The maps of the old town change (version 8).
- `StreetMap.blocks()` left out land at an edge of the map that no road reaches.
- Small towns with a highway failed if a country road crosses the highway twice.
- **BREAKING:** Streets that leave the map counted as dead ends, so the grid city and the
  old town had only about half of the dead ends that `TownStyle.dead_end_share` asks for.
  All generated maps change (version 5).
- `generate_one(driving_cycle=...)` had no effect on the default agents of freight contexts.
- Agents from an `agent_pool` keep the `soc_beg` of their template. It was
  overwritten with a random value.
- Instances whose agents have their own `driving_cycle` can be loaded again: the cycle was
  ignored when loading, so the saved solution was rejected.
- Propagating a route that reaches a station with a negative SoC raised `ValueError`; the
  route is now reported as infeasible.
- Propagating a route with a negative load raised `ValueError`; the route is now reported
  as infeasible.
- `examples/12_pyvrp_roundtrip.py` assigned every PyVRP stop to the wrong request, since
  PyVRP 0.14 numbers clients from 0. It now also passes on the maximum drive time, and
  requires `pyvrp>=0.14`.
- `compatible_station_kinds` is now enforced by the constructive heuristic, the solution
  validator, and the scenario check; before, it was stored but ignored. Saved solutions
  that visit an incompatible station no longer load. Instances without restrictions are
  unchanged.
- **BREAKING:** A visit is now late only if its service *starts* after the time window
  closes; before, service had to *end* by then. `tw_late`, `tw_pickup_late`, and
  `tw_delivery_late` therefore mean the latest start of service. Routes are unchanged,
  but delays and objectives are lower for affected seeds, so three golden objectives
  (all DARP) were updated.
- The constructive heuristic no longer keeps a charging stop (and its station copy)
  when recharging did not make the request servable. Some seeds, mainly DARP under
  `STRESS`, now produce different solutions with fewer charging stops, and some that
  failed to generate now succeed. The golden seeds are unaffected.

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
