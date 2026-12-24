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
  scenario --> solve["ProblemSolution.build_feasible_solution"]
  solve -- "infeasible: try a larger fleet" --> fleet
  solve -- "no fleet up to max_agents works: new attempt" --> world
  solve -- "smallest feasible fleet found" --> instance["ProblemInstance"]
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
  ProblemSolution *-- BaseJourney : one per agent
  BaseJourney <|-- PassengerJourney
  BaseJourney <|-- FreightJourney
  ProblemScenario *-- Network
  ProblemScenario *-- BaseAgent
  ProblemScenario *-- BaseStation
  ProblemScenario *-- BaseRequest
```

- `ProblemScenario` is the problem: who, where, when, and the travel and cost functions.
- `ProblemSolution` holds one journey per agent. It also contains the constructive
  heuristic, the feasibility validator, and the solution plots.
- `BaseJourney` is an ordered list of visits. Changing it recomputes time, load, and SoC
  for every later visit.

## Modules

_Generated._

<!-- generated:modules -->
| Module | Purpose | Public classes |
|---|---|---|
| `core.py` | Basic data classes for EV/generic VRP and DARP problems. | `SpeedUnit`, `TimeUnit`, `PowerUnit`, `Validator`, `RequestKind`, `BaseRequest`, `PassengerRequest`, `FreightRequest`, `EnergyConsumptionModel`, `EnergyChargingModel`, `LoadCapacityModel`, `AgentKind`, `BaseAgent`, `PassengerAgent`, `FreightAgent`, `BaseStation`, `ChargingStation`, `BatterySwapStation`, `RefuelStation`, `DepotNode` |
| `generator.py` | EV/generic VRP and DARP scenario generator. | `InstanceGenerationError`, `InstanceMaker` |
| `instance.py` | Scenario classes for EV/generic VRP and DARP instances. | `ScenarioSize`, `ScenarioType`, `ScenarioArrival`, `ScenarioTiming`, `ScenarioStress`, `ProblemContext`, `ProblemContextConfig`, `RequestLoadClass`, `RequestDistanceClass`, `RequestTimingClass`, `RequestTimeWindowClass`, `SolutionStatus`, `ObjectiveComponents`, `ObjectiveCostParameters`, `ScenarioSpec`, `SolutionInfo`, `BaseSolutionNode`, `InitialSolutionNode`, `RequestSolutionNode`, `StationSolutionNode`, `FinalSolutionNode`, `JourneyFeasibilityError`, `BaseJourney`, `PassengerJourney`, `FreightJourney`, `ScenarioFeasibilityError`, `SolutionGenerationError`, `SolutionFeasibilityError`, `InstanceCompatibilityError`, `ProblemScenario`, `ProblemSolution`, `ProblemInstance` |
| `network.py` | Road-network utilities for VRP/DARP scenario generation. | `DrivingCycle`, `NodeType`, `NodeName`, `NetworkNode`, `Network` |
| `registry.py` | Registries mapping AGENT_TYPE/STATION_TYPE strings to concrete classes, used to resolve which class to instantiate when deserializing an agent/station from a dict. | `UnknownAgentTypeError`, `UnknownStationTypeError` |
<!-- /generated -->

Imports between modules, _generated_. Dotted arrows are typing-only or inside a function.

<!-- generated:dependencies -->
```mermaid
flowchart LR
  core -.-> network
  generator --> core
  generator --> instance
  generator --> network
  generator --> registry
  instance --> core
  instance --> network
  instance --> registry
  network --> core
  registry --> core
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

`as_needed` means that an agent leaves the depot with exactly the load its first stop
needs delivered.

## Default values

Sampling ranges per instance size, _generated_. `max_agents` is the upper limit for fleet
growth, not a target.

<!-- generated:sizes -->
| Kind | Size | requests | stations | duplicates | max_agents |
|---|---|---|---|---|---|
| passenger | XS | 3-6 | 0-1 | 0-1 | 2-3 |
| passenger | S | 5-8 | 0-2 | 0-1 | 2-4 |
| passenger | M | 10-15 | 2-3 | 1-3 | 3-6 |
| passenger | L | 20-25 | 4-5 | 3-4 | 6-12 |
| passenger | XL | 30-50 | 4-5 | 4-8 | 10-45 |
| passenger | XXL | 60-80 | 4-5 | 4-10 | 16-80 |
| freight | XS | 6-12 | 0-1 | 0-1 | 2-3 |
| freight | S | 10-16 | 0-2 | 0-1 | 2-4 |
| freight | M | 20-30 | 2-3 | 1-3 | 3-6 |
| freight | L | 40-50 | 5-6 | 9-12 | 25-60 |
| freight | XL | 60-100 | 6-8 | 13-18 | 70-110 |
| freight | XXL | 120-160 | 7-9 | 18-24 | 130-180 |
<!-- /generated -->

Built-in agents, _generated_.

<!-- generated:agents -->
| Agent | Max load | Battery | Minimum SoC | Max drive time |
|---|---|---|---|---|
| `PassengerAgent` | 6 passengers | 77 kWh | 0.25 | 8 h |
| `FreightAgent` | 1200 kg | 120 kWh | 0.25 | 10 h |
<!-- /generated -->

## Rules that must hold

| Rule | Enforced by |
|---|---|
| The same seed and parameters give the same scenario and solution. All randomness comes from `InstanceMaker._rng`. | `tests/regression/test_golden_seeds.py::test_fresh_instance_makers_reproduce_identical_output` |
| Saving an instance to JSON and loading it again loses nothing. | `tests/integration/test_json_persistence.py::test_to_json_from_json_round_trip` |
| Generated solutions pass `validate_solution_feasibility()`. | `tests/integration/test_generate_one_per_context.py::test_generate_one_succeeds_and_validates` |
| A failed insertion leaves the journey unchanged. | `tests/unit/test_instance_zero_cs_heuristic.py::test_infeasible_insert_leaves_journey_unchanged` |
| A charging stop that does not help is removed again. | `tests/regression/test_known_bugs_stay_fixed.py::test_failed_recharge_attempt_leaves_no_station_in_route` |
| A freight stop delivers before it picks up, and only what is on board. | `tests/regression/test_known_bugs_stay_fixed.py::test_freight_stop_cannot_deliver_more_than_currently_carried` |
| An agent's drive time counts from its departure, not from `t = 0`. | `tests/regression/test_known_bugs_stay_fixed.py::test_agent_delays_departure_instead_of_clocking_in_at_zero` |
| Scenarios without charging stations are supported. | `tests/integration/test_zero_stations.py::test_zero_station_generation_succeeds_and_validates` |
| Custom agent classes survive a JSON round trip through the maker's registry. | `tests/integration/test_pluggable_agents.py::test_custom_agent_json_round_trip_via_maker_registry` |

## Design decisions

- **Fleet size is an outcome, not an input.** The heuristic's success decides how many
  agents a scenario gets, so the scenario depends on the solution algorithm.
- **Energy use is computed on demand.** Agents are pluggable and may use any consumption
  formula, so only distances and times are precomputed.
- **Agents and stations are interfaces.** Other modules use only the `BaseAgent` and
  `BaseStation` methods, which is what allows non-electric vehicles.

## Known limitations

- **Time windows are soft.** Arriving early means waiting and leaving late is penalized
  in the objective. Neither the heuristic nor the validator rejects a late visit.
- **`compatible_station_kinds` is stored but not enforced.** Neither the heuristic nor
  the validator checks it, so an agent can be sent to an incompatible station.
- **The validator does not check how often a station copy is used.**
- **Charging is rare outside `STRESS`.** It depends on the instance size, the fleet, and
  the solution algorithm.
