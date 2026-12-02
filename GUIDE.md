# vrpmkr — Guide

The detailed reference for vrpmkr: the full feature list, the instance
sizing and demand model, project structure, reproducibility notes, and the
literature used in the development of this project.
See the root [README](README.md) for a quick overview, installation, and a
runnable quickstart.

## Full Feature List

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

Request load (light/medium/heavy) is sampled (rounded-up) as a percentage of a
reference agent capacity, and that percentage range is also `RequestKind`-specific:

| | Light | Medium | Heavy |
|---|---|---|---|
| `PASSENGER` (DARP-like) | 10-30% | 30-50% | 50-90% |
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
vrpmkr/
├── src/vrpmkr/        # the package: core, network, instance, generator modules
├── benchmarks/         # sampling-, generation-, and data-analysis scripts
├── examples/           # one runnable script per context / package feature
├── tests/              # test suite (see TESTING_PLAN.md)
├── TESTING_PLAN.md      # test strategy: unit / integration / regression
├── pyproject.toml       # build system, metadata, dependencies
├── requirements.txt     # pinned runtime dependency floors
├── requirements-dev.txt # + test/lint tooling
├── CHANGELOG.md
└── LICENSE
```

Within `src/vrpmkr/`:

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

## Benchmarks

Generated by
[`benchmarks/spatial_families.py`](benchmarks/spatial_families.py)
and [`benchmarks/suite_metrics.py`](benchmarks/suite_metrics.py)
(see [`benchmarks/README.md`](benchmarks/README.md) for how to reproduce or
extend this). All DARP, all sizes XS through XXL.

**Spatial families.** The same instance parameters (`size=L`, single depot),
generated under each of the three spatial-family settings -- `RANDOM`
requests are uniform across the grid; `CLUSTERED` concentrates them around a
handful of sampled centers; `MIXED` blends the two:

<p align="center">
  <img src="assets/spatial_families.png"
  width="90%"
  alt="Random vs Clustered vs Mixed spatial demand families">
</p>

**Cluster diagnostic.** A 2x3 grid (6 independent seeds): depots, cluster
centers with their 1-sigma and 3-sigma (truncation) circles, and sample
demand-location draws, for a `CLUSTERED`, `NORMAL`-stress scenario --
the fast way to sanity-check cluster count, size, separation, and weighting
without paying for a full scenario build.

<p align="center">
  <img src="assets/cluster_diagnostic.png"
  width="90%"
  alt="Cluster geometry diagnostic across six seeds">
</p>

**Generation efficiency.** Mean number of constructive-heuristic attempts
before a scenario is accepted as feasible, by spatial family and timing
regime (marginalized over load class and stress level). Every family stays
close to a single attempt on average -- generation rarely needs to retry at
all, even under `TIGHT` time windows:

<p align="center">
  <img src="assets/generation_efficiency.png"
  width="90%"
  alt="Generation efficiency by spatial family and timing regime">
</p>

**Emergent fleet size vs. scale.** Fleet size is never sampled up front (see
"Dynamic fleet-size growth" above) -- this shows what it converges to in
practice, single-depot, across the full size range:

<p align="center">
  <img src="assets/fleet_growth.png"
  width="90%"
  alt="Emergent fleet size vs instance scale">
</p>

| Size | Mean requests (N) | Mean fleet, TIGHT | Mean fleet, LOOSE |
|---|---|---|---|
| XS | ~4 | 1.1 | 1.0 |
| S | ~7 | 1.0 | 1.2 |
| M | ~13 | 1.4 | 1.6 |
| L | ~22 | 3.2 | 5.4 |
| XL | ~40 | 15.3 | 20.3 |
| XXL | ~63 | 34.0 | 36.0 |

Fleet size grows roughly in step with request count through `M`, then climbs
more steeply from `L` onward -- consistent with more stops needing more
schedule/time-window capacity regardless of how light each one is (see
"Instance sizing and demand realism" above). `LOOSE` timing consistently
needs a somewhat larger fleet than `TIGHT` at the same size: wider windows
spread requests across a longer effective day, and a single agent's
`max_drive_time_h` shift can only cover so much of that span.


## Examples

The package features and API usage are explained in the illustrative examples found
in [`examples/`](examples). Check  **[`examples/README.md`](examples/README.md)**
for the full index.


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
- Akbay, M. A., & Blum, C. (2025). EVRPGen: A web-based instance generator
  for the electric vehicle routing problem with road junctions and road types.
  Software Impacts, 25, 100778. https://doi.org/10.1016/j.simpa.2025.100778 --
  we recently discovered this package with a similar name, which prompted us
  to rename our repo to `vrpmkr`. It did not influence our development, but
  it is added here for completeness.

And, for solving (not generating) instances:

- **[PyVRP](https://github.com/PyVRP/PyVRP)** is a state-of-the-art VRP
  *solver* -- complementary rather than overlapping. A natural pipeline is
  generating a benchmark suite here, then solving each instance with PyVRP
  (or any other solver) and comparing against this package's constructive
  baseline. See `examples/12_pyvrp_roundtrip.py` for a worked round trip
  (generate -> solve with PyVRP -> import the solution back -> plot with
  our own methods).
