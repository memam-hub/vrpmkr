# Tests

What is tested at which level, and what a change needs, is in
[`TESTING_PLAN.md`](../TESTING_PLAN.md).

```bash
pip install -e ".[dev]"   # once
pytest -m "not slow"      # before every push
pytest                    # everything
pytest tests/unit         # one level only
```

| Folder | Content |
|---|---|
| `unit/` | One class or function at a time, one file per topic |
| `integration/` | Whole instances through the public functions, and all examples and benchmarks |
| `regression/` | Recorded results, fixed bugs, and limits on time and memory |
| `data/` | Measures of real cities, made by `scripts/measure_streets.py` and `scripts/measure_reference_cities.py` |

`conftest.py` contains fixtures and helpers for all files: scenarios built by hand
(`make_scenario`), generated instances (`generate`), and maps that all tests share
(`town_map`).
