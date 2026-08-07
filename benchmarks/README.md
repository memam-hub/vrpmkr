# Benchmarks

The scripts behind the images found in [`GUIDE.md`](../GUIDE.md#benchmarks)
and the root [`README.md`](../README.md#screenshots). None of these are runnable
feature demos like [`examples/`](../examples/) -- they are data analysis and
image generation scripts, not API usage tutorials. The output data files appear
under `benchmarks/output/` and are gitignored. Manually update the files in the
[`assets`](../assets) directory when/if needed.

| Script | Description |
|---|---|
| `network_and_routes.py` | The images at root README's Screenshots section. Kept here for bookkeeping. |
| `spatial_families.py` | RANDOM/CLUSTERED/MIXED spatial-family comparison, and a cluster-geometry diagnostic (`InstanceMaker._plot_cluster_diagnostic`) across several seeds -- both without building a full scenario. Check docstring for more information. |
| `suite_metrics.py` | Full-suite generation-efficiency and emergent-fleet-size metrics, every size XS through XXL. Genuinely slow (minutes, not seconds). Check docstring for more information. |

## Output

Generated files follow this structure:

```
output/
├── figures/    # all generated figures (by any benchmarking script)
├── data/       # suite_manifest.json -- suite_metrics.py's full manifest
└── suite/      # per-scenario JSON + plots, one subfolder per size -- from generate_suite itself
```

## Analytics
Consider updating this directory on adding new features or modifying existing ones.
