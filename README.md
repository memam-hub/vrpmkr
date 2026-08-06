# evrpgen

[![CI](https://github.com/memam-hub/evrpgen/actions/workflows/ci.yml/badge.svg)](https://github.com/memam-hub/evrpgen/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Status: Alpha (v0.1.0).** The API may still change without a major
> version bump (this project follows [Semantic Versioning](https://semver.org/)
> once it reaches 1.0.0). Functionality is tested and working -- see
> [`CHANGELOG.md`](CHANGELOG.md) for what is currently shipped -- note that
> this is an early release, not yet fully tested by external users.

**evrpgen** generates reproducible, feasibility-checked benchmark instances
(with constructive-heuristic reference solutions) for a family of **electric
vehicle routing problems**: Dial-a-Ride (DARP), general pickup-and-delivery
(VRPPD), pure backhaul (VRPB), pure linehaul/delivery (VRPL), and mixed
delivery-pickup (VRPMDP). Every instance is generated from an explicit seed,
so the exact same scenario (and its heuristic solution) can be reproduced by
anyone, anywhere.

It was built for researchers and students who need realistic, scalable
EV-VRP/DARP test instances -- for exact solvers (MILP), metaheuristics (ALNS,
genetic algorithms, ...), or learning-based (neural) solvers -- without hand
-crafting instance data.

## Features

- **Five problem contexts, one engine.** `DARP`, `VRPPD`, `VRPB`, `VRPL`, and
  `VRPMDP` share the same constructive heuristic, feasibility validator, and
  plotting/reporting stack -- pick a context and the request/agent classes,
  and depot load policy, follow automatically.
- **Multi-depot dispatch.** Any number of depots per instance; each agent is
  assigned to (and returns to) exactly one, at generation time or via a
  user-supplied fleet.
- **Pluggable agents and stations.** `BaseAgent`/`BaseStation` are abstract
  interfaces (`can_carry`/`max_load`/`energy_per_trip` for agents;
  `replenish_time`/`replenish_value` for stations) -- internal code never
  reaches into a concrete class's internals, so you can supply your own agent
  or station implementations, including non-electric vehicles (see
  `examples/11_pluggable_agents.py`). Two default agent presets ship
  built-in (`PassengerAgent`, a VW ID Buzz-like shuttle bus; `FreightAgent`,
  a VW E-Crafter-like delivery truck), or supply your own pool of
  `(agent_template, depot_name)` pairs to mix vehicle models/capacities and
  control dispatching depots.
- **Multiple replenishment kinds.** Beyond SoC-curve `ChargingStation`,
  built-in `BatterySwapStation` (near-fixed swap duration, resets to full)
  and `RefuelStation` (near-instant, proportional) cover other
  resource-replenishment patterns; supply your own `station_pool` to mix
  kinds in one instance. Agent<->station compatibility is explicit
  (`compatible_station_kinds`, or the validated `link_agent_stations`
  helper) rather than assuming every agent can use every station.
- **Custom classes round-trip through JSON.** `InstanceMaker(seed=...,
  context=...)` can bind a maker to one context for its lifetime, which
  unlocks `register_agent_class`/`register_station_class`: your custom
  classes are then resolvable when reloading a saved instance, via a
  registry that falls back to the built-ins.
- **Physics-based energy modeling** (for the built-in electric presets). A
  linearized, load-aware battery discharge model (aerodynamic drag, rolling
  resistance, drivetrain efficiency, regenerative braking) and configurable
  charging model.
- **Configurable driving cycles.** `DrivingCycle.cadc_urban()` (CADC-based,
  passenger cars; the network-wide nominal default for DARP instances),
  `DrivingCycle.cadc_freight()` (CADC-based, freight; `FreightAgent`'s own
  default), or `DrivingCycle.constant(speed_m_s)` for simpler scenarios.
  If needed, a specific agent can be linked to its own uniquely-defined
  cycle (`agent.driving_cycle = ...`), overriding the network's nominal one.
  Nonetheless, request time windows are always inferred from the nominal cycle
  for consistent instance generation (cf. `examples/07_driving_cycles.py`).
- **Realistic duty-cycle constraint.** Agents have a `max_drive_time_h` cap
  (default: 8h for passenger and 10h for freight) on total elapsed time
  (workday) after departing from depot. Initial delays are supported to model
  work shifts, where an agent can idle at its depot to delay the workday start
  rather than always starting at t=0.
- **Dynamic fleet-size growth.** Fleet size is not sampled up front: instances
  start from a minimal fleet and grow it (via exponential-probe + binary
  search over the constructive heuristic's own feasibility outcome) until it
  succeeds, up to a safety cap to prevent instance explosion.
- **Balanced suite generation.** For given problem size(s), a balanced suite
  of request parameters can be generated with `InstanceMaker.generate_suite()`,
  sweeping ranges of spatial layout, arrival pattern, time-window tightness,
  and stress-testing -- all with reproducible seeding.
- **Full (de)serialization.** Scenarios and solutions round-trip through JSON;
  a flat, normalized `to_learning_features()` export is also available for
  neural/learning-based solvers.
- **Built-in plotting.** Network layout, agent routes, timing diagrams, SoC,
  and load-over-time, all working uniformly across every problem context.

## Installation

Requires **Python 3.11+** (uses `enum.StrEnum`).

```bash
git clone https://github.com/memam-hub/evrpgen.git
cd evrpgen
pip install .

# or, for development (editable install + test/lint tools):
pip install -e ".[dev]"
```

Runtime dependencies: `numpy`, `matplotlib` (see `pyproject.toml` /
`requirements.txt` for pinned floors).

## Quickstart

```python
from evrpgen import (
    InstanceMaker,
    ProblemContext,
    ScenarioSize,
    ScenarioType,
    ScenarioArrival,
    ScenarioTiming,
    ScenarioStress,
)

maker = InstanceMaker(seed=42)
instance = maker.generate_one(
    ScenarioSize.S,
    ScenarioType.RANDOM,
    ScenarioArrival.INCREASING,
    ScenarioTiming.LOOSE,
    ScenarioStress.NORMAL,
    context=ProblemContext.DARP,
)

instance.solution.validate_solution_feasibility()  # raises if infeasible
instance.scenario.plot_network()  # depots, requests, stations
instance.solution.plot_routes()  # agent routes over the network
instance.to_json("darp_instance.json")  # store instance for later / sharing
```

See **[`examples/`](examples/)** for a runnable script per problem context
(DARP, VRPPD, VRPB, VRPL, VRPMDP) and per major feature: heterogeneous
fleets (with custom depots, driving cycles, and station-kind linking together),
suite generation, JSON persistence, learning-feature export, driving cycles,
fully custom (including non-electric) agent/station classes, and a round
trip through PyVRP -- see **[`examples/README.md`](examples/README.md)**
for the full index.

## Problem Contexts _(At a glance)_

| Context  | Request shape                         | Agent starts / ends at depot | Typical use case                          |
|----------|----------------------------------------|-------------------------------|--------------------------------------------|
| `DARP`   | Two nodes (pickup + delivery), passengers | empty / empty              | Ride-sharing / dial-a-ride shuttle fleets  |
| `VRPPD`  | One node, any mix of pickup/delivery (kg) | empty / empty              | General freight pickup-and-delivery        |
| `VRPB`   | One node, pickup only (kg)              | empty / full                  | Pure backhaul (collection only)           |
| `VRPL`   | One node, delivery only (kg)            | full / empty                  | Pure linehaul (distribution only)         |
| `VRPMDP` | One node, delivery-then-pickup (kg)     | empty / empty                  | Mixed distribution-collection (milk run)  |

## Instance Sizing and Demand Specifications

`InstanceMaker.size_ranges` (a validated property; assign to it to customize)
is nested by `RequestKind`, not one shared table: a DARP-like (`PASSENGER`)
request creates 2 network nodes (pickup + delivery), a VRP-like (`FREIGHT`)
request creates 1, so at the same nominal request count a DARP instance would
have roughly double the graph complexity of a freight one. Freight's
`"requests"` bounds are set to double the passenger table's at every size to
compensate; freight also needs a substantially higher `"max_agents"` ceiling
at `L`+ sizes than a naive doubling would suggest, since more stops need more
schedule/time-window capacity regardless of how light each one is --
empirically measured (see `tests/regression/test_golden_seeds.py`'s history
for the exact numbers), not a rule of thumb.

Request load (light/medium/heavy) is sampled as a percentage of a reference
agent capacity, and that percentage range is also `RequestKind`-specific:

| | Light | Medium | Heavy |
|---|---|---|---|
| `PASSENGER` (DARP-like) | 10-30% | 30-50% | 50-70% |
| `FREIGHT` (VRP-like) | 2-8% | 8-12% | 12-16% |

Freight's bands are deliberately much smaller than passenger's, and were
checked directly against a real Solomon (1987) instance's exact demand
figures (not just the general "small share of capacity" convention) --
R101's demand/capacity ratios span 1-14.5%, closely matching the 2-16% range
above.

Service time and time-window width also differ by `RequestKind`. Passenger's
service time is continuous-by-load (a fixed boarding overhead plus a
per-passenger share); freight's is flat per load-class, uniformly sampled
within each class's range (light 2-5, medium 5-10, heavy 10-20 minutes) --
matching Solomon's own convention of one flat service time per instance,
verified directly against R101's data. Freight time windows also get their
own width range, separate from passenger's (TIGHT 30-45 min, LOOSE 45-90
min vs. passenger's 10-15/15-30 min) -- grounded in Solomon's
roughly-constant window-to-scheduling-horizon ratio (~1/23, checked against
both a short- and long-horizon real instance) applied to freight's own
`max_drive_time_h`.

## Project Structure

```
evrpgen/
├── src/evrpgen/        # the package: core, network, instance, generator modules
├── examples/           # one runnable script per context / package feature
├── tests/              # test suite (see TESTING_PLAN.md)
├── TESTING_PLAN.md      # test strategy: unit / integration / regression
├── pyproject.toml       # build system, metadata, dependencies
├── requirements.txt     # pinned runtime dependency floors
├── requirements-dev.txt # + test/lint tooling
├── CHANGELOG.md
└── LICENSE
```

Within `src/evrpgen/`:

- **`core.py`** -- requests (`PassengerRequest`, `FreightRequest`), the
  abstract `BaseAgent`/`BaseStation` interfaces and their built-in
  implementations (`PassengerAgent`, `FreightAgent`, `ChargingStation`,
  `BatterySwapStation`, `RefuelStation`), energy/load models, depots. The
  data layer; no generation logic.
- **`registry.py`** -- resolves `agent_type`/`station_type` strings to
  classes when deserializing (a small built-in registry, extended by each
  `InstanceMaker`'s own registrations).
- **`network.py`** -- node naming, the `Network` container (distance/time
  matrices), `DrivingCycle` presets, and network plotting.
- **`instance.py`** -- `ProblemContext`, `ScenarioSpec`, `ProblemScenario`,
  the constructive heuristic (`ProblemSolution.build_feasible_solution`),
  feasibility validation, and all reporting/plotting/learning-feature export.
- **`generator.py`** -- `InstanceMaker`: the public entry point
  (`generate_one`, `generate_suite`) tying everything together with
  reproducible sampling.

## Reproducibility

Every instance is generated from an explicit integer seed
(`InstanceMaker(seed=...)`, or a per-call `seed=` override). The same seed and
parameters always produce the same scenario and the same heuristic solution.
`generate_suite()` derives per-scenario seeds deterministically from a
`base_seed`, so a full suite is reproducible end to end.

## Testing

```bash
pip install -e ".[dev]"
pytest -m "not slow"   # fast subset (~30s)
pytest                 # everything, including slow tests (~2 min)
```

361 tests across unit/integration/regression categories -- see
**[`TESTING_PLAN.md`](TESTING_PLAN.md)** for the strategy and
**[`tests/README.md`](tests/README.md)** for layout and more run options.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) -- setup, what to run before
submitting a PR, and the naming/visibility conventions the codebase follows.

## Related Work

This project's demand-generation and energy/charging conventions build
directly on the following:

- Solomon, M. M. (1987). Algorithms for the vehicle routing and scheduling
  problems with time window constraints. *Operations Research*, *35*(2),
  254--265. https://doi.org/10.1287/opre.35.2.254 -- the foundational
  VRPTW benchmark family (customer distribution, time-window structure);
  this project's load-percentage bands and freight time-window widths were
  checked directly against real Solomon instance data, not just the general
  convention (see "Instance sizing and demand realism" above).
- Schneider, M., Stenger, A., & Goeke, D. (2014). The electric
  vehicle-routing problem with time windows and recharging stations.
  *Transportation Science*, *48*(4), 500--520.
  https://doi.org/10.1287/trsc.2013.0490 -- extended Solomon's instances
  with charging stations and battery constraints, establishing the
  short-horizon/long-horizon (narrow/wide time-window) instance-family
  convention this project's TIGHT/LOOSE timing classes echo.
- Montoya, A., Guéret, C., Mendoza, J. E., & Villegas, J. G. (2017). The
  electric vehicle routing problem with nonlinear charging function.
  *Transportation Research Part B: Methodological*, *103*, 87--110.
  https://doi.org/10.1016/j.trb.2017.02.004 -- the piecewise charging-curve
  approach this project's `EnergyChargingModel` follows.
- Barlow, T. J., Latham, S., McCrae, I. S., & Boulter, P. G. (2009). A
  reference book of driving cycles for use in the measurement of road
  vehicle emissions (PPR354). *TRL Limited*.
  https://assets.publishing.service.gov.uk/media/5a7984f440f0b642860d8c2d/ppr-354.pdf
  -- the source for deriving the Common Artemis Driving Cycle (CADC)
  parameters for the different transportation agents (passenger and
  freight) in urban settings.
- Xu, W., Zhang, C., Cheng, M., & Huang, Y. (2022). Electric vehicle routing
  problem with simultaneous pickup and delivery: Mathematical modeling and
  adaptive large neighborhood search heuristic method. *Energies*, *15(23)*,
  9222. https://doi.org/10.3390/en15239222 -- physics-based agent energy
  modeling; the parameters of the default agent models were verified against
  their reported values.
- Daysalilar, M., Uyguroglu, F., Nicolosi, G., & Meyers, A. (2026).
  SynthCharge: An electric vehicle routing instance generator with
  feasibility screening to enable learning-based optimization and
  benchmarking. *arXiv*. https://arxiv.org/abs/2603.03230 -- the direct
  inspiration for this project's spatial-family generation approach
  (random/clustered/mixed layouts, a cluster-mix ratio, feasibility
  screening before accepting an instance). At the time of writing,
  SynthCharge's methodology is described in the paper but no public code
  release (PyPI or GitHub) is available -- to our knowledge, our package
  is the first open-source implementation of this general class of
  feasibility-screened EV routing instance generator.

And, for solving (not generating) instances:

- **[PyVRP](https://github.com/PyVRP/PyVRP)** is a state-of-the-art VRP
  *solver* -- complementary rather than overlapping. A natural pipeline is
  generating a benchmark suite here, then solving each instance with PyVRP
  (or any other solver) and comparing against this package's constructive
  baseline. See `examples/12_pyvrp_roundtrip.py` for a worked round trip
  (generate -> solve with PyVRP -> import the solution back -> plot with
  our own methods).

## Dedication

This project spanned many weeks of conceptualizing, drafting, coding, testing,
bug-fixing, and finally shipping. I decided to release it as an open-source
software to promote [FAIR](https://www.nature.com/articles/s41597-022-01710-x)
coding principles, with the hope of aiding fellow researchers studying vehicle
routing problems and operations research, particularly those who struggle with
finding usable data for evaluating their algorithms -- as much as I do.
Finally, many thanks, and my deepest gratitude to S., A., and Y. :)

## License

MIT -- see [`LICENSE`](LICENSE).

## Citation

If you use evrpgen in academic work, please cite it -- see
[`CITATION.cff`](CITATION.cff). Citation details for the accompanying paper
will be added there once it is published; the software itself can already
be cited via the file as-is.
