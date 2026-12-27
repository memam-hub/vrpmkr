# Examples

Install the package from the root of the repository, then run any script:

```bash
pip install -e ".[examples]"
python examples/01_darp_quickstart.py
```

Each script prints a summary and saves its plots and files to `examples/output/`. To open a
plot in a window, pass `show=True` to its `plot_*` call.

| Script | Shows |
|---|---|
| **First steps** | |
| [`01_darp_quickstart.py`](01_darp_quickstart.py) | Generate, validate, and plot a passenger instance |
| [`02_vrpb_backhaul_multidepot.py`](02_vrpb_backhaul_multidepot.py) | Freight pickups with two depots |
| [`03_vrpl_linehaul.py`](03_vrpl_linehaul.py) | Freight deliveries |
| [`04_vrpmdp_mixed_stops.py`](04_vrpmdp_mixed_stops.py) | Stops that both deliver and pick up |
| [`05_vrppd_general_freight.py`](05_vrppd_general_freight.py) | Any mix of deliveries and pickups |
| [`17_basic_problems.py`](17_basic_problems.py) | Basic problems, without energy, streets, or time windows |
| **Vehicles and streets** | |
| [`06_custom_fleet_and_depots.py`](06_custom_fleet_and_depots.py) | Different vehicles, depots, and kinds of charging stations |
| [`07_driving_cycles.py`](07_driving_cycles.py) | Driving cycles, top speeds, and traffic |
| [`15_street_routes.py`](15_street_routes.py) | Fastest routes on your own street map |
| [`16_generated_towns.py`](16_generated_towns.py) | Generated grid cities, old towns, and small towns |
| **Saving and sharing** | |
| [`08_suite_generation.py`](08_suite_generation.py) | A balanced set of instances |
| [`09_json_persistence.py`](09_json_persistence.py) | Files with a whole instance, and recipes that recreate it |
| [`10_learning_features_export.py`](10_learning_features_export.py) | Normalized features for learning-based solvers |
| [`14_evrptw_files.py`](14_evrptw_files.py) | Benchmark files in the format of Schneider et al. (2014) |
| **Your own code** | |
| [`11_pluggable_agents.py`](11_pluggable_agents.py) | Your own vehicle and station classes, here with a diesel van |
| [`12_pyvrp_roundtrip.py`](12_pyvrp_roundtrip.py) | An external solver ([PyVRP](https://github.com/PyVRP/PyVRP)) |
| [`13_custom_algorithm.py`](13_custom_algorithm.py) | Your own solution algorithm |
