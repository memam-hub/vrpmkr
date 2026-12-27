# Guide

How to use each feature of vrpmkr, how instances are sized, and the literature behind it.
For installation and a first example, see the [README](README.md).

## Problem contexts

A context fixes what requests look like and how agents leave and return to their depot.

| Context | Requests | Agents start / end | Typical use |
|---|---|---|---|
| `DARP` | Passengers, with a pickup and a delivery location | empty / empty | Ride-sharing, dial-a-ride shuttles |
| `VRPPD` | Freight stops with any mix of delivery and pickup | as needed / empty | General pickup and delivery |
| `VRPB` | Freight stops with pickup only | empty / full | Collection |
| `VRPL` | Freight stops with delivery only | full / empty | Distribution |
| `VRPMDP` | Freight stops with delivery, then pickup | as needed / empty | Milk runs |

"As needed" means that an agent leaves the depot with the smallest load that covers every
delivery on its route.

## Features

**Fleet and depots**
- The fleet grows until the built-in heuristic finds a feasible solution, up to a limit per
  size. If visits are late, more agents are added as long as this lowers the total cost.
- `nr_depots` sets the number of depots. Every agent starts at one of them and returns to it.
- Default agents are similar to a VW ID. Buzz (`PassengerAgent`) and a VW e-Crafter
  (`FreightAgent`). For your own mix of vehicles and depots, pass `agent_pool`, a list of
  agents with the names of their depots
  ([example 6](examples/06_custom_fleet_and_depots.py)).

**Energy and charging**
- Energy use depends on speed, load, air and rolling resistance, and recuperation. Charging
  follows a piecewise linear curve.
- Besides `ChargingStation`, there are `BatterySwapStation` (fixed time) and
  `RefuelStation` (time proportional to the amount). Pass a mix as `station_pool`.
- An agent can be limited to some kinds of stations (`compatible_station_kinds`, or
  `InstanceMaker.link_agent_stations()`).
- Default agents start with 80-100% charge and rarely recharge. To make charging common,
  lower `InstanceMaker.initial_charge`, e.g., to `(0.3, 0.35)`. Agents from an `agent_pool`
  keep their own `soc_beg`.
- For problems without energy, give the agents `EnergyConsumptionModel.none()` and pass
  `station_pool=[]`. With a constant speed and without time windows, the result is the
  basic capacitated vehicle routing problem, at any size
  ([example 17](examples/17_basic_problems.py)).

**Speeds** ([example 7](examples/07_driving_cycles.py))
- All agents drive by the WLTC, the test cycle for cars and vans, including the time they
  stand still. Its four phases range from side streets (19 km/h on average) to highways
  (92 km/h). Straight-line trips count as city trips: the longer, the more on main roads.
- Change the cycle for an instance (`driving_cycle=`) or an agent
  (`agent.driving_cycle`), the top speed of an agent (`max_speed_km_h`, 80 km/h for
  `FreightAgent`), or the traffic (`traffic=TrafficLevel.LIGHT`).
- The time windows of the requests suit the slowest agent of the `agent_pool`.

**Streets**
- By default, agents travel in straight lines. With `streets=StreetMap(...)`, all locations
  are on the streets of your map, and every agent takes its own fastest route, also with
  one-way streets. The kind of road selects the phase of the driving cycle, and the speed
  limit caps it. Distances, times, energy, costs, and plots follow the routes
  ([example 15](examples/15_street_routes.py)).
- With `streets=TownStyle.old_town()`, a map is generated from the seed. See
  [Generated towns](#generated-towns).

**Your own code**
- `BaseAgent` and `BaseStation` are interfaces, so vehicles do not have to be electric
  ([example 11](examples/11_pluggable_agents.py)). To load saved instances with your own
  classes, bind the maker to a context, `InstanceMaker(seed=..., context=...)`, and
  register them with `register_agent_class()` and `register_station_class()`.
- Any algorithm can solve an instance: subclass `SolutionAlgorithm` and call
  `ProblemInstance.solve_with(algorithm)`. The result is validated, and the objective is
  computed in the same way for all algorithms
  ([example 13](examples/13_custom_algorithm.py), and
  [example 12](examples/12_pyvrp_roundtrip.py) with PyVRP).

**Output**
- `to_json()` saves a scenario with its solution, and `recipe()` a small file that recreates
  it. See [Reproducibility](#reproducibility).
- `generate_suite()` generates a balanced set of instances with all spatial types, arrival
  patterns, and time windows ([example 8](examples/08_suite_generation.py)). See
  [Suites](#suites).
- `to_learning_features()` returns normalized features for learning-based solvers
  ([example 10](examples/10_learning_features_export.py)).
- Plots show the network, routes, timing, charge, and load.

## Limits

These limits hold for every algorithm. A journey that violates one is infeasible, and the
validator rejects it. The fleet grows until all limits hold.

| `ScenarioLimits` | DARP default | Freight default | Meaning |
|---|---|---|---|
| `max_delay_min` | 15 | None | How late service may start after its window has closed. None: delays are only penalized (soft windows). 0: hard windows. |
| `max_ride_factor` | 2.5 | 2.5 (no effect) | Longest time on board, as a multiple of the direct trip. |
| `allows_charging_with_passengers` | No | No (no effect) | Whether an agent may visit a station with passengers on board. |

| Agent | Default | Meaning |
|---|---|---|
| `max_shift_h` | 8 h passenger, 10 h freight | Time from leaving the depot until returning, including waiting and charging. Agents leave just in time for their first request. |
| `max_cost` | None | Cost of dispatch, operation, and charging in euros. |

Ride time counts from leaving the pickup until service starts at the delivery. It exceeds
the direct trip if passengers share the vehicle, or if they wait on board until their
delivery window opens. In the second case, the agent picks the passenger up later, within
the pickup window. Every generated request can be served within 2.5 times the direct trip.

**Shared rides.** Several rides can be on board at the same time: routes such as
`["p_1", "p_2", "d_1", "d_2"]` are valid, and capacity, ride time, and delay are checked for
all of them. Your own algorithm can build them with `BaseJourney.insert_request()` and its
`delivery_idx`. The built-in heuristic delivers each passenger right after the pickup.

**Penalties.** `ObjectiveCostParameters` sets the cost of delays (`cost_dly`, 0.625 € per
minute by default) and of waiting (`cost_wtg`, 0 by default). Pass it as `objective_costs` to
`generate_one()` or `generate_suite()`. Delays also affect the size of the fleet: a higher
penalty gives more agents and fewer late visits, and with 0, the fleet is only as large as
the limits require.

## Size and demand

**Size.** The number of requests, stations, and agents per size is listed in
[`ARCHITECTURE.md`](ARCHITECTURE.md#default-values). Assign to
`InstanceMaker.size_ranges` to change it, or pass exact numbers with `ScenarioSize.CUSTOM`.
XS and S have 5-15 requests, like the small instances of Schneider et al. (2014), L has up
to 100, like those of Solomon (1987), and XL and XXL are for heuristics. A ride has two
locations, so the largest passenger sizes have fewer requests than the freight ones.

**Load.** Loads are a share of the capacity of the largest agent, rounded up:

| | Light | Medium | Heavy |
|---|---|---|---|
| Passengers | 10-30% | 30-50% | 50-90% |
| Freight | 2-8% | 8-12% | 12-16% |

The freight shares follow Solomon (1987), where they are 1-14.5% in instance R101.

**Working day.** Every request fits into a fixed working day: 8 h for passengers and 10 h
for freight, including the way back to the depot. More requests make an instance denser,
not longer. The arrival pattern sets the gaps between requests. If they run past the end of
the day, all of them are moved closer together. Small instances can end earlier.

**Time windows.** Passenger windows are 10-15 min (TIGHT) or 15-30 min (LOOSE) wide, around
the 15 min of Cordeau (2006). Freight windows are 30-60 min (TIGHT) or 60-240 min (LOOSE)
wide, i.e., 5-10% or 10-40% of the working day. In the type-1 instances of Solomon (1987),
80% of the windows cover 4-47% of the horizon. About 75% of the freight stops have a window,
and the others can be served all day (78% in Solomon's instances). Set
`InstanceMaker.freight_window_share` to change this.

**Service time.** Passengers take 1 min each, as in set b of Cordeau (2006). Freight takes
2-5 min (light), 5-10 min (medium), or 10-20 min (heavy) per operation. That suits freight
deliveries. Parcel deliveries are much shorter, at about 2.5 min per stop.

**Clustered rides.** In clustered and mixed scenarios, either the pickups or the deliveries
are in the clusters (`clustered_ends`), and the other ends are where the demand is, or
anywhere without streets. Pickups are the default.

## Suites

`InstanceMaker.generate_suite(outdir)` saves a set of instances for one problem context: 48
per size by default, i.e., four for each combination of spatial type, arrival pattern, and
time windows. Half of the clustered and mixed rides have clustered pickups, the others
clustered deliveries.

| File | Content |
|---|---|
| `RRP_M_07_RIT.json`, etc. | An instance with its solution |
| `map.json` | The street map, if there is one. All instances share it, but each has its own depots, stations, and requests. |
| `manifest.json`, `manifest.csv` | A row per instance: settings, files, sizes, attempts, and time |
| `suite.recipe.json` | A few kB, from which all other files are generated again |

```python
maker.generate_suite("suite", streets=TownStyle.old_town(), context=ProblemContext.VRPL)
instance = ProblemInstance.from_json("suite/FRP-D_M_07_RIT.json")  # finds its map
InstanceMaker.suite_from_recipe("suite/suite.recipe.json", "again")  # the same files
```

- The instances refer to `map.json`, so share the whole folder or only the recipe.
  `instance.to_json(path)` saves a loaded instance as a single file with its map.
- With `map_per_size=True`, each size gets its own generated map.

**Names** consist of a prefix, the size, a number, and three letters: spatial type
(`R`andom, `C`lustered, `M`ixed), arrival (`I`ncreasing, `O`verlapping), and time windows
(`T`ight, `L`oose). The prefix stands for the kind of problem:

| Prefix | Problem | Context |
|---|---|---|
| `RRP` | Ride routing problem | `DARP` |
| `FRP-D` | Freight routing problem, deliveries | `VRPL` |
| `FRP-P` | Freight routing problem, pickups | `VRPB` |
| `FRP-DP` | Freight routing problem, delivery and pickup at every stop | `VRPMDP` |
| `FRP-X` | Freight routing problem, any mix | `VRPPD` |

## Generated towns

| `TownStyle` | Map | Streets | Collector streets | Main roads | Others |
|---|---|---|---|---|---|
| `grid_city()` | 12 x 12 km | 30 km/h, many of them one-way | 30 km/h | 50 km/h | |
| `old_town()` | 10 x 10 km | 30 km/h, most of them one-way, narrow lanes in the center | 30 km/h | 50 km/h | |
| `small_town()` | 8 x 8 km, a town with villages | 30 km/h | none | 50 km/h | country roads 100 km/h; optional: a highway 130 km/h, with ramps 50 km/h |

The grid city looks like large North American cities, and the other two like European towns.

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
  (`collector_share`). With the same limit, they are as slow as side streets. Try
  `collector_limit_km_h=40.0` for collectors with few driveways.
- **One-way streets.** In the old town, about 60% of the side streets and a third of the
  main roads and collectors are one-way, as in real cities. Every place can be reached and
  left again. All roads for both directions are single lines: divided roads are left out,
  and with them the turns that a median prevents.
- **Highway.** With `has_highway=True`, a highway passes the small town. It has one or two
  junctions, each with four one-way ramps, and passes over or under all other roads.
- **Locations** are on streets. The density of requests falls from the center outwards.
  Almost none are outside of towns and villages, and none on highways or ramps. `RANDOM`
  uses the whole map, `CLUSTERED` a few neighborhoods or villages, and `MIXED` both.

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
  the whole map (up to 1.2 MB), unless you save the map to a file of its own:
  `instance.to_json(path, map_file=...)`. Generating a map takes a few seconds.
- **Realism.** Roads follow a field of directions (Chen et al., 2008). Their connectivity,
  lengths, directions, one-way streets, and trips are compared with real places, measured
  in OpenStreetMap by `scripts/measure_streets.py`, and with Boeing (2019). For known
  differences, see the [limitations](ARCHITECTURE.md#known-limitations).

See [example 16](examples/16_generated_towns.py).

## E-VRPTW files

`load_evrptw()` and `save_evrptw()` read and write the text format of Schneider et al. (2014),
which SynthCharge uses as well ([example 14](examples/14_evrptw_files.py)). For 12 instances
with five customers, the exact optima of the imported scenarios match the published
distances.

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

## Reproducibility

The same seed and parameters always give the same scenario and the same heuristic solution.
Set the seed with `InstanceMaker(seed=...)` or for a single call with `seed=`.
`generate_suite()` derives all its seeds from `base_seed`.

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

A whole [suite](#suites) has one recipe, for `InstanceMaker.suite_from_recipe()`.

## Benchmarks

All of them have one depot. The scripts are in [`benchmarks/`](benchmarks/README.md).

**Spatial types.** Requests are spread over the whole map (`RANDOM`), around a few centers
(`CLUSTERED`), or both (`MIXED`). On a street map, they also follow the land use. 100
freight stops:

<p align="center">
  <img src="assets/spatial_families_freight.png" width="90%"
  alt="Freight stops of the three spatial types, without streets and in an old town">
</p>

For rides, only one end follows the spatial type, here the pickup. 50 rides:

<p align="center">
  <img src="assets/spatial_families_rides.png" width="90%"
  alt="Pickups and deliveries of the three spatial types, without streets and in an old town">
</p>

**Fleet and time.** Means over 12 instances per row, one for each combination of settings.
All 288 were feasible at the first attempt. The time was measured on one core of a cloud
server. The last three columns are the steps on the old town: requests with depots and
stations, distances between all places, and solution, which includes all fleet sizes that
were tried. The map itself took 5 s, once.

| Rides | Mean number | Vehicles, TIGHT | Vehicles, LOOSE | Total, no streets (s) | Total, old town (s) | Requests (s) | Distances (s) | Solution (s) |
|---|---|---|---|---|---|---|---|---|
| XS | 5 | 2.3 | 1.7 | 0.01 | 0.47 | 0.20 | 0.23 | 0.01 |
| S | 12 | 3.2 | 2.7 | 0.02 | 0.77 | 0.24 | 0.46 | 0.04 |
| M | 38 | 5.7 | 4.3 | 0.13 | 1.58 | 0.44 | 0.97 | 0.11 |
| L | 80 | 8.0 | 7.8 | 0.63 | 4.23 | 0.90 | 2.37 | 0.72 |
| XL | 200 | 17.7 | 17.8 | 3.18 | 12.01 | 2.26 | 6.13 | 2.81 |
| XXL | 400 | 32.2 | 32.7 | 8.19 | 25.32 | 4.10 | 11.11 | 8.08 |

| Freight stops | Mean number | Vehicles, TIGHT | Vehicles, LOOSE | Total, no streets (s) | Total, old town (s) | Requests (s) | Distances (s) | Solution (s) |
|---|---|---|---|---|---|---|---|---|
| XS | 5 | 1.0 | 1.0 | 0.00 | 0.19 | 0.08 | 0.11 | 0.00 |
| S | 12 | 1.8 | 1.8 | 0.01 | 0.29 | 0.06 | 0.21 | 0.01 |
| M | 38 | 4.2 | 4.2 | 0.07 | 0.93 | 0.10 | 0.75 | 0.04 |
| L | 100 | 10.2 | 10.5 | 0.28 | 2.68 | 0.13 | 2.09 | 0.26 |
| XL | 292 | 30.8 | 29.2 | 1.05 | 6.56 | 0.11 | 4.94 | 0.86 |
| XXL | 785 | 80.8 | 77.7 | 4.78 | 19.27 | 0.16 | 12.69 | 3.66 |

<p align="center">
  <img src="assets/generation_times.png" width="90%"
  alt="Time per instance and step against the number of requests, for rides and freight stops">
</p>

<p align="center">
  <img src="assets/fleet_growth.png" width="90%"
  alt="Number of vehicles against the number of requests, for rides and freight stops">
</p>

The width of the time windows hardly changes the freight fleets, as capacity decides how
many vehicles these stops need: no visit is late.

**Room for your algorithm.** The built-in heuristic is made to prove feasibility within
seconds, not to find short routes. [PyVRP](https://github.com/PyVRP/PyVRP)
solved the same freight pickups with hard time windows and without energy, with the same
fleet (means over four instances per size):

| Size | Stops | Distance, built-in (km) | Distance, PyVRP (km) | Difference | Vehicles, built-in | Vehicles, PyVRP | Time, built-in (s) | Time, PyVRP (s) |
|---|---|---|---|---|---|---|---|---|
| S | 12 | 79 | 43 | +85% | 1.8 | 1.8 | 0.00 | 5 |
| M | 37 | 207 | 80 | +159% | 4.2 | 4.2 | 0.01 | 10 |
| L | 100 | 497 | 170 | +193% | 10.5 | 10.0 | 0.02 | 30 |
| XL | 299 | 1,164 | 416 | +180% | 30.5 | 29.8 | 0.12 | 60 |
| XXL | 799 | 2,656 | 999 | +166% | 80.8 | 79.2 | 0.63 | 120 |

The heuristic serves the stops in the order in which they open. So use its solution as a
starting point or an upper limit, not as a measure of quality.

## Related work

The demand, energy, and street models build on the following:

- Solomon, M. M. (1987). Algorithms for the vehicle routing and scheduling
  problems with time window constraints. *Operations Research*, *35*(2),
  254--265. https://doi.org/10.1287/opre.35.2.254 -- the
  classic VRPTW instances. The loads and freight time windows follow them.
- Schneider, M., Stenger, A., & Goeke, D. (2014). The electric
  vehicle-routing problem with time windows and recharging stations.
  *Transportation Science*, *48*(4), 500--520.
  https://doi.org/10.1287/trsc.2013.0490 -- Solomon's instances
  with charging stations and batteries.
- Montoya, A., Guéret, C., Mendoza, J. E., & Villegas, J. G. (2017). The
  electric vehicle routing problem with nonlinear charging function.
  *Transportation Research Part B: Methodological*, *103*, 87--110.
  https://doi.org/10.1016/j.trb.2017.02.004 -- the piecewise linear
  charging curve of `EnergyChargingModel`.
- United Nations Economic Commission for Europe (2014). *Global technical regulation No.
  15: Worldwide harmonized Light vehicles Test Procedure*. -- the speeds of the WLTC,
  class 3b, taken from the package [`wltp`](https://pypi.org/project/wltp/).
- Xu, W., Zhang, C., Cheng, M., & Huang, Y. (2022). Electric vehicle routing
  problem with simultaneous pickup and delivery: Mathematical modeling and
  adaptive large neighborhood search heuristic method. *Energies*, *15(23)*,
  9222. https://doi.org/10.3390/en15239222 -- the energy model of the
  agents. The parameters of the default agents were verified against its values.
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
  the standard DARP instances. The passenger time windows and service times follow them.
- Akbay, M. A., & Blum, C. (2025). EVRPGen: A web-based instance generator
  for the electric vehicle routing problem with road junctions and road types.
  *Software Impacts*, *25*, 100778. https://doi.org/10.1016/j.simpa.2025.100778 --
  an independent generator with road junctions and road types.
- Chen, G., Esch, G., Wonka, P., Müller, P., & Zhang, E. (2008). Interactive procedural
  street modeling. *ACM Transactions on Graphics*, *27*(3).
  https://doi.org/10.1145/1360612.1360702 -- the method behind the generated towns.
- Boeing, G. (2019). Urban spatial order: Street network orientation, configuration, and
  entropy. *Applied Network Science*, *4*, 67. https://doi.org/10.1007/s41109-019-0189-1 --
  measures of real cities with which the generated towns are compared.

To solve instances with another solver, see [PyVRP](https://github.com/PyVRP/PyVRP), a
state-of-the-art solver for vehicle routing problems, and
[example 12](examples/12_pyvrp_roundtrip.py).
