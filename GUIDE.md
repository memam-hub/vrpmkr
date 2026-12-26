# vrpmkr — Guide

The detailed reference for vrpmkr: the full feature list, the instance
sizing and demand model, reproducibility notes, and the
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
- **Pluggable solution algorithms.** Subclass `SolutionAlgorithm`, implement
  `solve(scenario)`, and run it with `ProblemInstance.solve_with(algorithm)`. The result
  is validated, and the objective is computed the same way for every algorithm. See
  `examples/13_custom_algorithm.py`, and `examples/12_pyvrp_roundtrip.py` for an
  external solver.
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
- **Realistic driving speeds.** All agents drive by the WLTC (`DrivingCycle.wltc()`), the
  test cycle for cars and vans, including the time they stand still. Its four phases range
  from slow side streets (19 km/h on average) to highways (92 km/h). Straight-line trips
  count as city trips: the longer, the more on main roads. Set another cycle for an
  instance (`generate_one(driving_cycle=...)`) or an agent (`agent.driving_cycle`), a top
  speed per agent (`max_speed_km_h`, 80 km/h for `FreightAgent`), and dense or light
  traffic (`generate_one(traffic=...)`). See `examples/07_driving_cycles.py`. With an
  `agent_pool`, the time windows of the requests suit its slowest agent.
- **Street maps.** By default, agents travel in straight lines. With
  `generate_one(..., streets=StreetMap(...))`, all locations are on the streets of the
  map, and every agent takes its own fastest route, respecting one-way streets. The kind
  of road selects the phase of the driving cycle, and the speed limit caps it. Distances,
  travel times, energy use, costs, and plots follow these routes. See
  `examples/15_street_routes.py`.
- **Generated towns.** With `streets=TownStyle.grid_city()`, `old_town()`, or
  `small_town()`, every instance gets its own map, from its seed. See
  [Generated towns](#generated-towns).
- **Hard limits per agent.** `max_shift_h` (default: 8h for passenger and 10h for
  freight agents) limits the total elapsed time after leaving the depot, including
  waiting and charging. Agents can leave later to start their shift just in time.
  `max_cost` (default: no limit) limits the cost of dispatch, operation, and charging.
- **Hard limits per scenario.** `ScenarioLimits` sets the maximum delay and passenger
  ride time, e.g., `generate_one(..., limits=ScenarioLimits(max_delay_min=0.0))` for
  hard time windows. See [Limits](#limits).
- **Dynamic fleet-size growth.** Fleet size is not sampled up front: instances
  start from a minimal fleet and grow it (via exponential-probe + binary
  search over the constructive heuristic's own feasibility outcome) until it
  succeeds, up to a safety cap to prevent instance explosion.
- **Balanced suite generation.** For given problem size(s), a balanced suite
  of request parameters can be generated with `InstanceMaker.generate_suite()`,
  sweeping ranges of spatial layout, arrival pattern, and time-window tightness --
  all with reproducible seeding.
- **Initial charge.** Default agents start with 80-100% charge and rarely need to
  recharge. Lower `InstanceMaker.initial_charge`, e.g., to `(0.3, 0.35)`, to make
  charging common. Agents from an `agent_pool` keep their own `soc_beg`.
- **Full (de)serialization.** Scenarios and solutions round-trip through JSON;
  a flat, normalized `to_learning_features()` export is also available for
  neural/learning-based solvers.
- **E-VRPTW benchmark files.** `load_evrptw()` and `save_evrptw()` read and write the text
  format of Schneider et al. (2014), which SynthCharge uses as well. For 12 instances
  with five customers, the exact optima of the imported scenarios match the published
  distances. See [E-VRPTW files](#e-vrptw-files).
- **Built-in plotting.** Network layout, agent routes, timing diagrams, SoC,
  and load-over-time, all working uniformly across every problem context.

## Instance Sizing and Demand Specifications

`InstanceMaker.size_ranges` (a validated property; assign to it to customize)
is nested by `RequestKind`, not one shared table: a DARP-like (`PASSENGER`)
request creates 2 network nodes (pickup + delivery), a VRP-like (`FREIGHT`)
request creates 1, so at the same nominal request count a DARP instance would
have roughly double the graph complexity of a freight one. Freight's
`"requests"` bounds are set to double the passenger table's at every size to
compensate. `"max_agents"` is only an upper limit for fleet growth.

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

**Working day.** Every request fits into a fixed working day: 8 h for passenger and
10 h for freight contexts, including the way back to the depot. More requests therefore
make an instance denser, not longer. The arrival pattern sets the gaps between requests;
if they run past the end of the day, all of them are moved closer together. Small
instances can end earlier.

**Time windows.** Passenger windows are 10-15 min (TIGHT) or 15-30 min (LOOSE) wide,
around the 15 min of the Cordeau (2006) instances. Freight windows are 30-60 min (TIGHT)
or 60-240 min (LOOSE) wide, i.e., 5-10% or 10-40% of the working day. In the type-1
instances of Solomon (1987), 80% of the windows cover 4-47% of the horizon. About 75% of
the freight stops have a window, and the others can be served all day; in Solomon's
instances, it is 78%. Set `InstanceMaker.freight_window_share` to change this.

**Service time.** Passenger service takes 1 min per passenger, like set b of Cordeau
(2006). Freight service is flat per load class (light 2-5, medium 5-10, heavy 10-20
min per operation). That suits freight deliveries; parcel deliveries are much shorter,
at about 2.5 min per stop.

### Generated towns

| `TownStyle` | Map | Streets | Collector streets | Main roads | Others |
|---|---|---|---|---|---|
| `grid_city()` | 12 x 12 km | 30 km/h, many of them one-way | 30 km/h | 50 km/h | |
| `old_town()` | 10 x 10 km | 30 km/h, most of them one-way, narrow lanes in the center | 30 km/h | 50 km/h | |
| `small_town()` | 8 x 8 km, a town with villages | 30 km/h | none | 50 km/h | country roads 100 km/h; optional: a highway 130 km/h, with ramps 50 km/h |

```python
instance = maker.generate_one(..., streets=TownStyle.old_town())  # map from the seed
town = TownStyle.old_town().make_map(seed=7)  # one map for many
style = replace(TownStyle.small_town(), nr_villages=(5, 5))  # your own style
style = replace(TownStyle.small_town(), has_highway=True)  # with a highway
```

- **Land use.** Every block is residential, mixed, commercial, industrial, public, open
  space, or farmland. Shops are in the center and along main roads, industry at the edge of
  the town, and farmland outside. `StreetMap.blocks()` returns the blocks, and plots show
  them. For your own maps, set `Street.left` and `Street.right`; without them, land use has
  no effect.
- **Center.** The streets of the old town and the small town run in rings only near the
  central square (`ring_reach_m`). In half of the small towns, the main roads pass around
  the center, and in the others they lead to the square (`around_share`).
- **Quarters** in the small town are linked by few side streets, as if walls, railways, or
  fields were between them (`quarter_m`). This makes trips about as long as in real towns.
- **Collector streets** gather the traffic of side streets and lead to a main road. They
  make up 15% of the length of the streets in the grid city, and 10% in the old town
  (`collector_share`). With the same limit, they
  are as slow as side streets. Try `collector_limit_km_h=40.0` for collectors with few
  driveways.
- **One-way streets.** In the old town, about 60% of the side streets and a third of the
  main roads and collectors are one-way, as in real cities. Every place can be reached and
  left again. All roads for both directions are single lines: divided roads are left out,
  and with them the turns that a median prevents.
- **Highway.** With `has_highway=True`, a highway passes the small town. It has one or two
  junctions, each with four one-way ramps, and passes over or under all other roads.
- **Locations** are on streets. The density of requests falls from the center outwards.
  Almost none are outside of towns and villages, and none on highways or ramps. `RANDOM` uses the
  whole map, `CLUSTERED` a few neighborhoods or villages, and `MIXED` both.

  | Location | Where |
  |---|---|
  | Ride | 80% from or to a home, the others between shops, work, and public buildings |
  | Freight delivery | Mostly shops, but also homes, industry, and public buildings |
  | Freight pickup | Mostly industry and shops |
  | Depot | Main road in an industrial area; for rides also a commercial one |
  | Charging station | Main road near shops or public buildings, or a highway junction |

  These preferences are assumptions, not measured values. They are attributes of
  `InstanceMaker`: `REQUEST_LAND_USES`, `DEPOT_LAND_USES`, and `STATION_LAND_USES`.
- **Rides** cover 10-30%, 30-60%, or more than 60% of the side of the map.
- **Recipes** contain the style and the seed instead of the map. A saved instance contains
  the whole map (up to 1.2 MB). Generating a map takes a few seconds.
- **Realism.** Roads follow a field of directions (Chen et al. 2008, *Interactive procedural
  street modeling*, [doi:10.1145/1360612.1360702](https://doi.org/10.1145/1360612.1360702)).
  Connectivity, dead ends, street lengths, and orientation are compared with real cities
  (Boeing 2019, *Urban spatial order*,
  [doi:10.1007/s41109-019-0189-1](https://doi.org/10.1007/s41109-019-0189-1)). The number
  of crossings per km² is compared with squares of the same size in real cities, measured
  with OpenStreetMap data by `scripts/measure_reference_cities.py`. Known differences: see
  the limitations in [ARCHITECTURE.md](ARCHITECTURE.md#known-limitations).

See `examples/16_generated_towns.py`.

### Limits

| | DARP default | Freight default | Meaning |
|---|---|---|---|
| `max_delay_min` | 15 | None | How late service may start after its window has closed. None: delays are only penalized (soft windows). 0: hard windows. |
| `max_ride_factor` | 2.5 | 2.5 (no effect) | Longest time on board, as a multiple of the direct trip. |

The limits hold for every algorithm: journeys report a violation as infeasible, and the
validator rejects it. The fleet grows until they hold.

Ride time counts from leaving the pickup until service starts at the delivery. It exceeds
the direct trip if passengers share the vehicle, or if they wait on board until their
delivery window opens. In the second case, the agent picks the passenger up later, within
the pickup window. Every generated request can be served within 2.5 times the direct trip.

## E-VRPTW Files

`load_evrptw(path)` returns a `ProblemInstance` in the `VRPL` context with hard time
windows. One unit of distance becomes 1 km and one unit of time 1 min, and the objective
is the total distance. Two things are not part of the format and can be set:

- **Number of agents** (`nr_agents`): by default, a small fleet for which the built-in
  algorithm finds a solution, which it does for all 92 instances of Schneider et al.
  (2014). If it finds none, the solution is empty, with one agent per customer.
- **Visits per station** (`station_copies`): 5 by default.

`save_evrptw(scenario, path)` writes `VRPL` or `VRPB` scenarios with one depot. The format
assumes a constant speed, linear energy use, and linear charging. Generated scenarios are
more detailed, so they can only be saved with `approximate=True`, which replaces these
features by averages. The result is a similar, but different problem.

## Project Structure

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the modules, the generation pipeline, and
the design rules.

## Reproducibility

Every instance is generated from an explicit integer seed
(`InstanceMaker(seed=...)`, or a per-call `seed=` override). The same seed and
parameters always produce the same scenario and the same heuristic solution.
`generate_suite()` derives per-scenario seeds deterministically from a
`base_seed`, so a full suite is reproducible end to end.

To share an instance, save its recipe, a small file with the seed, all arguments, and the
settings of the maker:

```python
instance.recipe().save("instance.recipe.json")
instance = InstanceMaker.from_recipe("instance.recipe.json")
```

A checksum proves that the recreated scenario is the same one, on Linux, Windows, and
macOS. Three limits apply:

- A recipe only works with the generator version that made it. Otherwise,
  `from_recipe()` raises a `RecipeError`. The complete instance file (`to_json()`) does
  not depend on the generator.
- A recipe recreates the built-in solution, not the solutions of other algorithms.
- Custom agent and station classes have to be passed to `from_recipe()`.

`generate_suite()` saves a recipe next to each instance.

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
demand-location draws, for a `CLUSTERED` scenario --
the fast way to sanity-check cluster count, size, separation, and weighting
without paying for a full scenario build.

<p align="center">
  <img src="assets/cluster_diagnostic.png"
  width="90%"
  alt="Cluster geometry diagnostic across six seeds">
</p>

**Generation efficiency.** Mean number of constructive-heuristic attempts
before a scenario is accepted as feasible, by spatial family and timing
regime (marginalized over load class). An attempt fails if the largest
allowed fleet (`max_agents`) cannot serve all requests within the limits:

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
| XS | ~4 | 2.3 | 2.1 |
| S | ~7 | 3.1 | 2.5 |
| M | ~12 | 4.1 | 3.8 |
| L | ~23 | 6.1 | 6.1 |
| XL | ~42 | 9.5 | 9.3 |
| XXL | ~70 | 12.3 | 13.3 |

Fleet size grows a little more slowly than the number of requests, since all of them fall
into the same working day, and a denser day has fewer gaps. These are DARP instances,
where the maximum delay of 15 min decides the fleet size.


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
  this project's load-percentage bands and freight time windows were
  checked directly against real Solomon instance data, not just the general
  convention (see "Instance Sizing and Demand Specifications" above).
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
- United Nations Economic Commission for Europe (2014). *Global technical regulation No.
  15: Worldwide harmonized Light vehicles Test Procedure*. -- the speeds of the WLTC,
  class 3b, taken from the package [`wltp`](https://pypi.org/project/wltp/).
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
  screening before accepting an instance). To our knowledge, our package is the
  first open-source implementation of this general class of feasibility-screened EV
  routing instance generator: it was released on 2026-08-06, before the authors
  published their own code (https://github.com/Merdo305/SynthCharge_v1.0) on
  2026-08-27.
- Cordeau, J.-F. (2006). A branch-and-cut algorithm for the dial-a-ride problem.
  *Operations Research*, *54*(3), 573--586. https://doi.org/10.1287/opre.1060.0283 --
  the standard DARP benchmark instances; our passenger time windows and service times
  follow them.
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
