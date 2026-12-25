# vrpmkr examples

Each script is self-contained and runnable directly:

```bash
pip install -e ".[dev]"          # from the project root, once
python examples/01_darp_quickstart.py
```

All examples save any generated figures/JSON under `examples/output/`
(created automatically, gitignored) and print a short summary to stdout, so
they run the same way locally or in CI/headless environments. Flip the
`show=True` argument on any `plot_*` call if you want an interactive window
instead.

| # | Script | Demonstrates |
|---|--------|--------------|
| 01 | `01_darp_quickstart.py` | The `DARP` context end to end: generate, validate, plot network/routes/timing. |
| 02 | `02_vrpb_backhaul_multidepot.py` | `VRPB` (pure backhaul), 2 depots, agents starting empty and ending full. |
| 03 | `03_vrpl_linehaul.py` | `VRPL` (pure linehaul/delivery), agents starting full and ending empty. |
| 04 | `04_vrpmdp_mixed_stops.py` | `VRPMDP`, every stop both delivers and picks up load. |
| 05 | `05_vrppd_general_freight.py` | `VRPPD`, an unconstrained per-stop mix of pickup/delivery/both. |
| 06 | `06_custom_fleet_and_depots.py` | A genuinely heterogeneous fleet: a user-supplied `agent_pool` dispatched from different named depots, one agent linked to its own custom `DrivingCycle`, and station-kind restrictions (`compatible_station_kinds`) so that agent can only recharge at compatible stations from a mixed `station_pool`. |
| 07 | `07_driving_cycles.py` | `DrivingCycle.wltc()` / `.constant()`, the effect of road, speed limit, top speed, and traffic, and setting a cycle for an instance or a single agent. |
| 08 | `08_suite_generation.py` | `generate_suite()`: a small balanced, reproducible multi-scenario suite with a manifest, `size_ranges` customization, and `ProblemInstance.plot()` (all five plot kinds in one call, on a single instance). |
| 09 | `09_json_persistence.py` | Saving/loading a full instance (scenario + solution) to/from JSON, and recreating it from a small recipe. |
| 10 | `10_learning_features_export.py` | `to_learning_features()`: a flat, normalized export for learning-based (neural) solvers. |
| 11 | `11_pluggable_agents.py` | Fully custom (non-electric!) agent and station classes, `InstanceMaker` context binding, class registration, `link_agent_stations`, and JSON round-tripping of custom classes. |
| 12 | `12_pyvrp_roundtrip.py` | An external solver as a solution algorithm: solve an instance with [PyVRP](https://github.com/PyVRP/PyVRP), validate the result, and plot it with our own methods. Requires the optional `pyvrp` package (`pip install pyvrp`) -- not a dependency of this package. |
| 13 | `13_custom_algorithm.py` | Your own solution algorithm: `SolutionAlgorithm`, `ProblemInstance.solve_with()`, and changing routes with `insert_request()`/`remove_request()` in a small local search. |
| 14 | `14_evrptw_files.py` | Loading and saving E-VRPTW benchmark files in the format of Schneider et al. (2014) with `load_evrptw()` and `save_evrptw()`. |
| 15 | `15_street_routes.py` | A small `StreetMap` with a highway and a one-way street, on which fast and slow vans take different routes. |
| 16 | `16_generated_towns.py` | `TownStyle`: land uses and instances on generated grid cities, old towns, and small towns with villages, changing a style, and sharing a map between instances. |

Each script's docstring explains the specific API it exercises in more detail.
