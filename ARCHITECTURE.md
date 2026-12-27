# Architecture

How vrpmkr is put together, which rules hold it together, and why. What a class or
function does is documented in its docstring; how to use the package is in
[`GUIDE.md`](GUIDE.md).

Sections marked _generated_ are written by `scripts/update_architecture.py`. Do not
edit them by hand: change the code, then run the script. CI fails if they are stale or
if a linked test no longer exists.

## How an instance is generated

```mermaid
flowchart TD
  call["InstanceMaker.generate_one"] --> world["Sample stations, depots, clusters, requests"]
  world --> fleet["Sample n agents"]
  fleet --> scenario["Build Network and ProblemScenario"]
  scenario --> solve["ConstructiveHeuristic.solve"]
  solve -- "infeasible: try a larger fleet" --> fleet
  solve -- "no fleet up to max_agents works: new attempt" --> world
  solve -- "smallest feasible fleet, or a cheaper one with fewer delays" --> instance["ProblemInstance"]
  instance --> out["Validate, save as JSON, plot"]
```

The fleet size is found by doubling `n`, then bisecting. Each step rebuilds the network
and the scenario, and reruns the heuristic.

## Main classes

```mermaid
classDiagram
  InstanceMaker ..> ProblemInstance : creates
  ProblemInstance *-- ProblemScenario
  ProblemInstance *-- ProblemSolution
  ProblemSolution --> ProblemScenario : reads
  SolutionAlgorithm <|-- ConstructiveHeuristic
  SolutionAlgorithm ..> ProblemSolution : creates
  ProblemInstance ..> SolutionAlgorithm : solve_with
  ProblemSolution *-- BaseJourney : one per agent
  BaseJourney <|-- PassengerJourney
  BaseJourney <|-- FreightJourney
  ProblemScenario *-- Network
  ProblemScenario *-- BaseAgent
  ProblemScenario *-- BaseStation
  ProblemScenario *-- BaseRequest
```

- `ProblemScenario` is the problem: who, where, when, and the travel and cost functions.
- `ProblemSolution` is data: one journey per agent, plus solver information. Its
  `validate_solution_feasibility()` and `plot_*()` methods are shortcuts to the
  functions in `validation.py` and `plotting.py`.
- `SolutionAlgorithm` is the interface of every solution algorithm.
  `ConstructiveHeuristic` is the built-in one. `ProblemInstance.solve_with()` runs any of
  them on a finished instance, validates the result, and stores it.
- `BaseJourney` is an ordered list of visits. Changing it recomputes time, load, and SoC
  for every later visit.

## Modules

_Generated._

<!-- generated:modules -->
| Module | Purpose | Public classes |
|---|---|---|
| `core.py` | Basic data classes for EV/generic VRP and DARP problems. | `SpeedUnit`, `TimeUnit`, `PowerUnit`, `Validator`, `RequestKind`, `BaseRequest`, `PassengerRequest`, `FreightRequest`, `EnergyConsumptionModel`, `EnergyChargingModel`, `LoadCapacityModel`, `AgentKind`, `BaseAgent`, `PassengerAgent`, `FreightAgent`, `LinearFreightAgent`, `BaseStation`, `ChargingStation`, `BatterySwapStation`, `RefuelStation`, `DepotNode` |
| `driving_cycles.py` | Driving cycles: how fast vehicles really drive, including the time they stand still. | `TrafficLevel`, `DrivingCycle`, `DrivingProfile` |
| `evrptw.py` | Import and export of E-VRPTW instances in the text format of Schneider et al. |  |
| `generator.py` | EV/generic VRP and DARP scenario generator. | `InstanceGenerationError`, `InstanceMaker` |
| `instance.py` | A problem instance: a scenario together with its solution. | `InstanceCompatibilityError`, `ProblemInstance` |
| `journey.py` | Agent journeys: the visited nodes of one agent, and the propagation of time, load, and SoC along its route. | `BaseSolutionNode`, `InitialSolutionNode`, `RequestSolutionNode`, `StationSolutionNode`, `FinalSolutionNode`, `JourneyFeasibilityError`, `BaseJourney`, `PassengerJourney`, `FreightJourney` |
| `network.py` | Road-network utilities for VRP/DARP scenario generation. | `NodeType`, `NodeName`, `NetworkNode`, `Network` |
| `plotting.py` | Solution plots: routes, timing, SoC, and load, for every problem context. |  |
| `recipe.py` | Recipes: small files from which InstanceMaker recreates a generated instance or suite. | `RecipeError`, `InstanceRecipe`, `SuiteRecipe` |
| `registry.py` | Finds the class of a saved agent or station from its AGENT_TYPE or STATION_TYPE. | `UnknownAgentTypeError`, `UnknownStationTypeError` |
| `scenario.py` | The problem to solve: agents, requests, stations, depots, and network, with the travel and objective functions, and the learning-feature export. | `ScenarioFeasibilityError`, `ObjectiveComponents`, `ObjectiveCostParameters`, `ScenarioLimits`, `ProblemScenario` |
| `solution.py` | The solution to a scenario: one journey per agent, plus solver information. | `SolutionStatus`, `SolutionInfo`, `SolutionGenerationError`, `ProblemSolution` |
| `solvers/base.py` | The interface of every solution algorithm. | `SolutionAlgorithm` |
| `solvers/constructive.py` | The built-in constructive heuristic. | `ConstructiveHeuristic` |
| `spec.py` | Scenario vocabulary: sizes, spatial/temporal classes, problem contexts, and the scenario specification. | `ScenarioSize`, `ScenarioType`, `ScenarioArrival`, `ScenarioTiming`, `ClusteredEnds`, `ProblemContext`, `ProblemContextConfig`, `RequestLoadClass`, `RequestDistanceClass`, `RequestTimingClass`, `RequestTimeWindowClass`, `ScenarioSpec` |
| `streets.py` | Street maps: road networks, and the fastest routes of a vehicle on them. | `RoadClass`, `LandUse`, `Street`, `Block`, `StreetPosition`, `StreetRoute`, `RouteTable`, `StreetMap` |
| `style.py` | The look of all plots: colors, markers, and legends. | `Mark` |
| `towns.py` | Generated towns: street maps that look like a grid city, an old town, or a small town. | `TownGenerationError`, `TownStyle` |
| `validation.py` | Feasibility validation of a complete solution, whichever algorithm produced it. | `SolutionFeasibilityError` |
<!-- /generated -->

Imports between modules, _generated_, with `solvers/` shown as one box. Dotted arrows are typing-only or inside a function.

<!-- generated:dependencies -->
```mermaid
flowchart LR
  core -.-> driving_cycles
  driving_cycles --> core
  evrptw --> core
  evrptw --> driving_cycles
  evrptw --> generator
  evrptw --> instance
  evrptw --> network
  evrptw --> scenario
  evrptw --> solution
  evrptw --> spec
  generator --> core
  generator --> driving_cycles
  generator --> instance
  generator --> network
  generator --> recipe
  generator --> registry
  generator --> scenario
  generator --> solution
  generator --> spec
  generator --> streets
  generator --> towns
  instance --> core
  instance --> journey
  instance --> recipe
  instance --> scenario
  instance --> solution
  instance --> solvers
  instance --> spec
  instance --> streets
  journey --> core
  journey --> network
  journey -.-> scenario
  journey --> spec
  network --> core
  network --> driving_cycles
  network --> streets
  network --> style
  plotting --> core
  plotting --> journey
  plotting --> network
  plotting -.-> solution
  plotting --> style
  recipe -.-> scenario
  registry --> core
  scenario --> core
  scenario --> journey
  scenario --> network
  scenario --> registry
  scenario --> spec
  scenario --> style
  solution --> journey
  solution --> plotting
  solution --> scenario
  solution --> validation
  solvers --> core
  solvers --> journey
  solvers --> network
  solvers --> scenario
  solvers --> solution
  solvers --> spec
  spec --> core
  streets --> core
  streets --> driving_cycles
  streets --> recipe
  streets --> style
  towns --> core
  towns --> streets
  validation --> core
  validation --> journey
  validation --> network
  validation -.-> scenario
  validation -.-> solution
```
<!-- /generated -->

## Problem contexts

A scenario has exactly one context, which fixes the following. _Generated._

<!-- generated:contexts -->
| Context | Request | Agent | Start load | End load | Stop policy |
|---|---|---|---|---|---|
| `DARP` | `PassengerRequest` | `PassengerAgent` | empty | empty | na |
| `VRPPD` | `FreightRequest` | `FreightAgent` | as_needed | empty | any |
| `VRPB` | `FreightRequest` | `FreightAgent` | empty | full | pickup_only |
| `VRPL` | `FreightRequest` | `FreightAgent` | full | empty | delivery_only |
| `VRPMDP` | `FreightRequest` | `FreightAgent` | as_needed | empty | mixed |
<!-- /generated -->

`as_needed` means that an agent leaves the depot with the smallest load that covers every
delivery on its route.

## Default values

Sampling ranges per instance size, _generated_. `max_agents` is the upper limit for fleet
growth, not a target.

<!-- generated:sizes -->
| Kind | Size | requests | stations | duplicates | max_agents |
|---|---|---|---|---|---|
| passenger | XS | 5 | 1 | 0-1 | 5 |
| passenger | S | 10-15 | 2-3 | 0-1 | 15 |
| passenger | M | 20-50 | 4-8 | 1-2 | 25 |
| passenger | L | 60-100 | 20 | 1-2 | 35 |
| passenger | XL | 200 | 20-30 | 1-2 | 60 |
| passenger | XXL | 400 | 30-40 | 1-2 | 90 |
| freight | XS | 5 | 1 | 0-1 | 5 |
| freight | S | 10-15 | 2-3 | 0-1 | 10 |
| freight | M | 25-50 | 4-8 | 1-2 | 20 |
| freight | L | 100 | 20 | 1-2 | 35 |
| freight | XL | 200-400 | 20-30 | 1-2 | 80 |
| freight | XXL | 600-1000 | 30-40 | 1-2 | 180 |
<!-- /generated -->

Built-in agents, _generated_.

<!-- generated:agents -->
| Agent | Max load | Battery | Minimum SoC | Longest shift |
|---|---|---|---|---|
| `PassengerAgent` | 6 passengers | 77 kWh | 0.25 | 8 h |
| `FreightAgent` | 1200 kg | 120 kWh | 0.25 | 10 h |
<!-- /generated -->

## Rules that must hold

| Rule | Enforced by |
|---|---|
| The same seed and parameters give the same scenario and solution. All randomness comes from `InstanceMaker._rng`, including the seeds of street maps. | `tests/regression/test_golden_seeds.py::test_fresh_instance_makers_reproduce_identical_output` |
| A recipe recreates the same instance on every operating system, unless the generator version changes. | `tests/regression/test_generator_versions.py::test_scenarios_change_only_with_the_generator_version` |
| On a street map, every agent takes the fastest route for its own top speed, and distance, time, energy, and cost belong to this route. | `tests/integration/test_street_instances.py::test_solution_matches_a_calculation_by_hand` |
| Generated towns have the connectivity, dead ends, and street lengths of real cities. | `tests/unit/test_towns.py::test_held_out_maps_look_like_the_reference_cities` |
| Only ramps lead to the highway of a generated town, and they cross no other road. | `tests/unit/test_towns.py::test_only_ramps_lead_to_the_highway` |
| Main roads end at another main road or at the edge of the map. | `tests/unit/test_towns.py::test_main_roads_do_not_stop_abruptly` |
| Depots and stations are on main roads in suitable zones, and requests never in a park. | `tests/integration/test_town_instances.py::test_depots_are_on_main_roads_in_suitable_zones` |
| The blocks of a town cover the whole map without gaps. | `tests/unit/test_land_use.py::test_blocks_of_a_town_cover_the_whole_map` |
| No street turns more than once around the center. | `tests/unit/test_towns.py::test_no_street_is_a_spiral` |
| The phases of the WLTC match its published distances and average speeds. | `tests/unit/test_driving_cycles.py::test_phases_match_the_published_values` |
| The time windows leave enough time for the slowest agent of the pool. | `tests/integration/test_street_instances.py::test_time_windows_suit_the_slowest_agent` |
| Every request fits into a fixed working day: more requests make an instance denser, not longer. | `tests/unit/test_generator_working_day.py::test_all_requests_fit_into_the_working_day` |
| Saving an instance to JSON and loading it again loses nothing. | `tests/integration/test_json_persistence.py::test_to_json_from_json_round_trip` |
| Generated solutions pass `validate_solution_feasibility()`. | `tests/integration/test_generate_one_per_context.py::test_generate_one_succeeds_and_validates` |
| A failed insertion leaves the journey unchanged. | `tests/unit/test_instance_zero_cs_heuristic.py::test_infeasible_insert_leaves_journey_unchanged` |
| A charging stop that does not help is removed again. | `tests/regression/test_known_bugs_stay_fixed.py::test_failed_recharge_attempt_leaves_no_station_in_route` |
| A freight stop delivers before it picks up, and only what is on board. | `tests/regression/test_known_bugs_stay_fixed.py::test_freight_stop_cannot_deliver_more_than_currently_carried` |
| Rides can overlap within capacity and ride time, but no station is visited with passengers on board unless the limits allow it. | `tests/integration/test_shared_rides.py::test_station_with_passengers_on_board` |
| No visit exceeds the maximum delay; with 0, time windows are hard. | `tests/unit/test_limits.py::test_maximum_delay` |
| No passenger is on board for longer than allowed. The pickup is postponed instead of waiting on board. | `tests/unit/test_limits.py::test_passenger_boards_later_instead_of_waiting_on_board` |
| No agent exceeds its maximum cost or shift. | `tests/unit/test_limits.py::test_maximum_cost_covers_dispatch_operation_and_charging` |
| A visit is late only if its service starts after the window closes. | `tests/regression/test_known_bugs_stay_fixed.py::test_delay_counts_from_service_start_not_service_end` |
| An agent's shift counts from its departure, not from `t = 0`. | `tests/regression/test_known_bugs_stay_fixed.py::test_agent_delays_departure_instead_of_clocking_in_at_zero` |
| `solve_with()` never changes the scenario, and the same routes get the same objective whichever algorithm returns them. | `tests/integration/test_pluggable_algorithms.py::test_routes_alone_reproduce_the_built_in_solution` |
| An infeasible result is rejected, and the previous solution is kept. | `tests/integration/test_pluggable_algorithms.py::test_infeasible_result_is_rejected_and_the_old_solution_kept` |
| The validator does not trust the algorithm: it checks every rule itself. | `tests/unit/test_validation_rejects_malformed_solutions.py::test_broken_rule_is_rejected` |
| Agents only visit stations that they can use (`BaseAgent.can_use_station()`). | `tests/regression/test_known_bugs_stay_fixed.py::test_agents_only_charge_at_compatible_stations` |
| Scenarios without charging stations are supported. | `tests/integration/test_zero_stations.py::test_zero_station_generation_succeeds_and_validates` |
| Custom agent classes survive a JSON round trip through the maker's registry. | `tests/integration/test_pluggable_agents.py::test_custom_agent_json_round_trip_via_maker_registry` |
| Loading an E-VRPTW file and saving it again loses nothing; what the format cannot express is never dropped silently. | `tests/integration/test_evrptw_format.py::test_exact_round_trip` |

## Design decisions

- **Fleet size is an outcome, not an input.** The heuristic's success decides how many
  agents a scenario gets. If visits are late, agents are added one by one as long as this
  lowers the total cost, so that the penalty for delays counts with soft time windows. Only
  the built-in algorithm decides on the fleet, so that a seed gives the same scenario for
  every algorithm. It is a simple baseline: other algorithms may leave agents unused.
- **Energy use is computed on demand.** Agents are pluggable and may use any consumption
  formula, so only distances and times are precomputed.
- **Agents and stations are interfaces.** Other modules use only the `BaseAgent` and
  `BaseStation` methods, which is what allows non-electric vehicles.
- **The road decides the phase, not the speed limit.** A side street and a main road with
  the same limit have different speeds: about 19 and 37 km/h at 50 km/h. Speed limits and
  top speeds only cap the phase; the time at a standstill stays.
- **Trips belong to agents.** `Network` keeps one table of distances, times, and speeds for
  all agents that drive alike. Always pass the agent name to `dist()`, `time()`, and
  `segments()`: without it, they return nominal trips.
- **Routes are searched only from the places of an instance.** The routes between all
  crossings of an old town take about 1 min and 0.9 GB for each way of driving, and an
  instance with 1,000 stops needs about an eighth of them. Lengths and times are kept as
  tables, and a route itself is traced when it is needed.
- **Routes are compared in whole microseconds.** Equally fast routes are then really equal,
  and the order of the streets decides on every operating system.
- **A map depends only on its style and seed.** `TownStyle.make_map()` has its own random
  numbers, so that a recipe can store both instead of the map, and other settings of the
  instance do not change the map.
- **A suite shares one map, in a file of its own.** Its instances then differ only in what
  is on the map, and 288 of them need about 1 MB for it instead of 300 MB. An instance
  refers to the file with a checksum, so that a wrong map is noticed.
- **Clustered rides are split evenly in a suite, not drawn.** With few instances, a random
  draw could give clustered pickups to almost all of them.
- **Land use belongs to the sides of a street, not to lots.** Vehicles stop on the street,
  so lots would make files several times larger without changing any route. The blocks are
  found from the streets when needed.
- **Connectivity is set, not hoped for.** Streets are traced through a field of directions,
  and then removed until the map has the shares of four-way crossings and dead ends of the
  style. Long streets are removed first, and all places stay connected.
- **The number of crossings per km² comes from the shape of the blocks.** Real blocks are
  longer than wide (`TownStyle.block_aspect`), parks have no side streets, and industry has
  few. Square blocks everywhere give almost twice as many crossings as real cities have.
- **Quarters make trips longer.** Without them, every side street leads on in all
  directions, and no other setting makes trips in small towns as long as in reality. So
  most streets between quarters are left out before the shares of dead ends and four-way
  crossings are set.
- **The grid city is North American.** Its references are Chicago, Detroit, Denver, Edmonton,
  and Calgary. In the 18 European regions that `scripts/screen_places.py` has screened, none
  of the 33 cities with more than 500,000 people has a grid in its center, and only 15 of
  408 mid-size ones do. Grids in Europe are single districts, such as the Eixample in
  Barcelona, or small towns. They are also about twice as dense as the grid city: 80-175
  crossings per km² in the districts of Athens, Barcelona, Madrid, Milan, and Turin.
- **Rings stay close to the square.** In real towns, few streets follow rings around the
  center. So the circular part of the field ends early (`TownStyle.ring_reach_m`), and
  districts with their own direction cover the rest of an old town.
- **Small towns have two kinds of centers.** In some real towns, the main roads lead to the
  central square, and in others they pass around the old center. `TownStyle.around_share`
  sets how often each occurs. It matters for routes, as it decides which vehicles cross
  the center.
- **A generated map states its area.** The outermost crossings are not enough: a small town
  can have no road that leaves on one side.
- **One-way main roads need a way back.** Main roads and collectors become one-way in parts
  between two main roads, and only if there is a legal way back from the end to the start
  that is at most three times as long. So all places stay reachable, and no street has to
  be opened again.
- **Collectors are existing streets with a role.** They are chosen from the traced side
  streets before others are removed: long straight-on parts that start at a main road, as
  far as possible from main roads and collectors in the same direction. So
  `TownStyle.collector_share` changes the kinds of roads, but hardly the shape of the map.
- **Only ramps lead to a generated highway.** Its two directions are separate one-way roads,
  so no route turns around on it. All other roads pass over or under it, which on a map
  means crossing without a common node. It is optional, as urban maps are compared with
  real towns without highways.
- **Generators have their own versions.** The version in `recipe.py` changes only if the
  same recipe gives another instance, so most releases of vrpmkr keep it. Only the latest
  version can be run; an error names the release to use for older recipes.
- **Limits belong to the problem, not to the algorithm.** `ScenarioLimits` is part of the
  scenario, so every algorithm has to respect the same rules. Hard time windows are a
  maximum delay of 0, not a separate mode.

## Known limitations

- **Generated streets are too regular.** Blocks are more compact than in real places. The
  streets of the grid city are as long as the straight line; in its five references, they
  are 1-5% longer.
- **Streets in the grid city are a little too short.** Half of them are shorter than 95 m,
  compared with 102-118 m in the five references, and there are 3% more km of streets per km²
  than in the densest one. A whole number of streets has to fit between two main roads, so
  the length changes in steps, and the next one is too long (130 m).
- **There are no divided roads.** Main roads for both directions are single lines. In
  reality, a median prevents turning left, turning around, and reaching a stop on the other
  side, so some real trips are longer. In real cities, 25 to 56% of the main roads are
  divided. The scripts for real places count both sides of a divided road once.
- **Speeding up is not counted.** Energy use depends on the speeds of the driving cycle,
  but not on accelerating and braking, so it is too low in city traffic.
- **The built-in heuristic aims at feasibility, not at short routes.** It serves requests in
  the order in which they open. Its routes were about twice to three times as long as those
  of PyVRP on the same freight instances, with nearly the same number of vehicles (see the
  benchmarks in the guide).
- **The built-in heuristic does not share rides.** It delivers each passenger right after
  the pickup, so its fleets for DARP are larger than necessary. The data model, limits, and
  validator support shared rides, for other algorithms. A heuristic for them would need fast
  checks of insertions, as `insert_request()` computes the whole route again.
- **Charging is rare by default,** as agents start with 80-100% charge. A lower
  `InstanceMaker.initial_charge` makes it common. It also depends on the instance size,
  the fleet, and the solution algorithm.
