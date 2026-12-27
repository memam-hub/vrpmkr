# Benchmarks

These scripts make the figures and numbers in the [README](../README.md) and the
[guide](../GUIDE.md#benchmarks). To learn how to use the package, see the
[examples](../examples/README.md).

| Script | Makes |
|---|---|
| `readme_figure.py` | The picture of the README (`towns.png`), and the preview image of the repository (`preview.png`) |
| `spatial_families.py` | The comparison of the spatial types, for freight and for rides |
| `suite_metrics.py` | Attempts, fleet, and time per step for every size (a few minutes) |
| `compare_with_pyvrp.py` | The built-in heuristic compared with PyVRP (15 minutes) |

Everything is saved to `benchmarks/output/`, which is not part of the repository. To update
a figure in the documents, copy it to [`assets/`](../assets).
