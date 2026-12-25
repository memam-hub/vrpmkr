"""
Measure the street networks of real cities with OpenStreetMap data, as targets for the
generated towns of vrpmkr.

For every city, it downloads the streets for cars in a square around the given point,
and writes one row to reference_cities.csv. It prints a link to a map of the middle of
each square, to check the place. Cities already in the file are skipped, so if the
server is busy, just run the script again.

The results are in tests/data/reference_cities.csv, and the tests compare the generated
towns with them. Data: (c) OpenStreetMap contributors, ODbL, openstreetmap.org/copyright.

Install: pip install osmnx
Run:     python measure_reference_cities.py
"""

from __future__ import annotations

import csv
import statistics
from collections import Counter
from pathlib import Path

import networkx as nx
import osmnx as ox

OUTFILE = Path("reference_cities.csv")

# style, city, latitude, longitude, side of the square (m). The square must lie inside
# the built-up area, so it is smaller for smaller cities, and Dublin's leaves out the
# bay and Phoenix Park. Add or replace places as you like.
PLACES: list[tuple[str, str, float, float, float]] = [
    ("grid_city", "Chicago (west side)", 41.880, -87.720, 12_000.0),
    ("grid_city", "Detroit", 42.390, -83.100, 12_000.0),
    ("grid_city", "Minneapolis (south)", 44.930, -93.265, 6_000.0),
    ("grid_city", "Vancouver (south)", 49.240, -123.110, 6_000.0),
    ("old_town", "Vienna", 48.2082, 16.3738, 10_000.0),
    ("old_town", "Munich", 48.1374, 11.5755, 10_000.0),
    ("old_town", "Paris", 48.8566, 2.3522, 10_000.0),
    ("old_town", "Rome", 41.9028, 12.4964, 10_000.0),
    ("old_town", "Dublin", 53.3400, -6.2700, 6_000.0),
    ("old_town", "York", 53.9583, -1.0803, 4_000.0),
    ("old_town", "Paderborn", 51.7181, 8.7542, 4_000.0),
    ("small_town", "Rothenburg ob der Tauber", 49.3780, 10.1790, 1_600.0),
    ("small_town", "Noerdlingen", 48.8510, 10.4880, 1_600.0),
    ("small_town", "Dinkelsbuehl", 49.0690, 10.3190, 1_600.0),
    ("small_town", "Ludlow", 52.3700, -2.7120, 1_600.0),
    ("small_town", "Trim", 53.5530, -6.7930, 1_600.0),
    # a district with a famous grid, only to compare: not a target for any style
    ("comparison", "Barcelona (Eixample)", 41.3960, 2.1630, 1_600.0),
]


def download(latitude: float, longitude: float, side_m: float) -> nx.MultiDiGraph:
    """Return the streets for cars in a square around a point."""
    return ox.graph.graph_from_point(
        (latitude, longitude),
        dist=side_m / 2,
        dist_type="bbox",
        network_type="drive",
        retain_all=False,
    )


def measure(graph: nx.MultiDiGraph, side_m: float) -> dict[str, float]:
    """Return the statistics of a street network. Lengths in m, areas in km2."""
    projected = ox.projection.project_graph(graph)
    # one crossing of two wide roads has several nodes in OpenStreetMap
    merged = ox.simplification.consolidate_intersections(
        projected, tolerance=10, rebuild_graph=True, dead_ends=True
    )
    streets = ox.convert.to_undirected(merged)
    # OSMnx counts the streets at each node before it cuts out the square, so crossings
    # at the edge do not look like dead ends
    counts = [n for _, n in merged.nodes(data="street_count") if n]
    share = Counter(counts)
    lengths = [length for *_, length in streets.edges(data="length")]
    area_km2 = (side_m / 1000.0) ** 2
    return {
        "crossings_per_km2": sum(n >= 3 for n in counts) / area_km2,
        "crossings_per_km2_not_merged": sum(
            n >= 3 for _, n in projected.nodes(data="street_count")
        )
        / area_km2,
        "streets_per_node": statistics.mean(counts),
        "dead_ends": share[1] / len(counts),
        "four_way": share[4] / len(counts),
        "median_length_m": statistics.median(lengths),
        "km_of_streets_per_km2": sum(lengths) / 1000.0 / area_km2,
        "circuity": ox.stats.circuity_avg(ox.convert.to_undirected(projected)),
    }


def main() -> None:
    done = set()
    if OUTFILE.exists():
        with OUTFILE.open(newline="", encoding="utf-8") as file:
            done = {row["city"] for row in csv.DictReader(file)}
    for style, city, latitude, longitude, side_m in PLACES:
        if city in done:
            continue
        place = f"{latitude}/{longitude}"
        print(f"{city}: https://www.openstreetmap.org/#map=14/{place}", flush=True)
        try:
            found = measure(download(latitude, longitude, side_m), side_m)
        except (OSError, ValueError) as error:  # e.g., the server is busy
            print(f"  failed, run the script again later: {error}")
            continue
        row = {
            "style": style,
            "city": city,
            "latitude": latitude,
            "longitude": longitude,
            "side_m": side_m,
            **{name: round(value, 4) for name, value in found.items()},
        }
        is_new = not OUTFILE.exists()
        with OUTFILE.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            if is_new:
                writer.writeheader()
            writer.writerow(row)
        print(f"  {found['crossings_per_km2']:.0f} crossings per km2")
    print(f"Results: {OUTFILE.resolve()}")


if __name__ == "__main__":
    main()
