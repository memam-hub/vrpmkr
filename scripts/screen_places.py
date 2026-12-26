"""
Screen European towns and cities for street grids.

Reads regional extracts of OpenStreetMap from Geofabrik, and gives every town or city with
at least 5,000 people a layout: grid, mixed, or irregular. It uses the same streets and the
same rule as measure_streets.py, in a square around the middle of the place:

- small town, 5,000 to 50,000 people: 1.6 x 1.6 km
- mid-size city, up to 500,000 people: 4 x 4 km
- metropolitan, more people: 10 x 10 km

Districts of larger cities are screened too, in 1.6 x 1.6 km, and reported separately.

The number of people comes from OpenStreetMap and belongs to the municipality. Where it is
missing, a place tagged as "city" counts as a mid-size city and a "town" as a small town, and
the column "people" is empty. A person still has to check the places that are chosen.

The first run downloads the extracts into the folder "extracts". Every region gets its own
file in the folder "screened", and regions that have one are skipped: after a failure, run
the script again. All results together are in screened_places.csv.

Choose the parts of large countries instead of the whole country: the positions of all points
in an extract are kept in memory.
Data: (c) OpenStreetMap contributors, ODbL, openstreetmap.org/copyright. Extracts: Geofabrik.

Install: pip install osmnx==2.2.0 osmium rasterio scipy
Run:     python scripts/screen_places.py cataluna sachsen  (names of the regions)
         python scripts/screen_places.py --list spain      (regions of a country)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from typing import Any, NamedTuple

import osmium
import shapely
from measure_streets import (
    crossings_in,
    headings_of,
    merge_crossings,
    orientation,
    real_graph,
    streets_in,
)

INDEX = "https://download.geofabrik.de/index-v1.json"
EXTRACTS, SCREENED = Path("extracts"), Path("screened")
RESULT = Path("screened_places.csv")

SIDES_M = {"small_town": 1_600.0, "mid_size": 4_000.0, "metropolitan": 10_000.0}
SETTLEMENTS = ("city", "town", "village")
DISTRICTS = ("borough", "suburb", "quarter")
BUFFER_M = 500.0  # around every square, as in collect_reference_data.py
CELL_DEG = 0.02  # to find the streets near a place quickly
MIN_STREETS = 100  # with fewer, the layout depends on chance
SMALLER = (
    0.8  # a second square with this share of the side shows if the layout is stable
)

# The same streets as "drive" in OSMnx, which collect_reference_data.py uses
NO_STREETS = re.compile(
    "abandoned|bridleway|bus_guideway|construction|corridor|cycleway|elevator|escalator|"
    "footway|no|path|pedestrian|planned|platform|proposed|raceway|razed|rest_area|"
    "service|services|steps|track"
)
WITHOUT = {
    "area": re.compile("yes"),
    "access": re.compile("private"),
    "motor_vehicle": re.compile("no"),
    "motorcar": re.compile("no"),
    "service": re.compile(
        "alley|driveway|emergency_access|parking|parking_aisle|private"
    ),
}
WAY_TAGS = ("highway", "oneway", "junction", "name", "ref")

COLUMNS = [
    *("region", "country", "name", "kind", "size", "people", "latitude", "longitude"),
    *("side_m", "part_of", "is_complete", "streets", "crossings_per_km2", "dead_ends"),
    *("four_way", "layout", "layout_smaller", "orientation_order", "on_two_axes"),
    *("on_weaker_axis", "osm_id", "problem"),
]


class Place(NamedTuple):
    """
    A town, a city, or a district, with the square to screen.

    Attributes:
        people: Number of people, or None if OpenStreetMap does not say.
        size: One of SIDES_M.
        part_of: Name of a larger place whose square contains the middle of this one.
    """

    osm_id: int
    name: str
    kind: str
    latitude: float
    longitude: float
    people: int | None
    size: str
    part_of: str = ""

    @property
    def side_m(self) -> float:
        """Side length of the square."""
        return SIDES_M["small_town" if self.kind == "district" else self.size]


class Way(NamedTuple):
    """A street of OpenStreetMap. Points are (latitude, longitude)."""

    osm_id: int
    tags: dict[str, str]
    nodes: list[int]
    points: list[tuple[float, float]]


# --- regions --------------------------------------------------------------------------------


def load_regions() -> dict[str, dict[str, Any]]:
    """Return the regions that Geofabrik offers, by their id."""
    path = EXTRACTS / "index-v1.json"
    if not path.exists():
        _download(INDEX, path)
    features = json.loads(path.read_text(encoding="utf-8"))["features"]
    return {f["properties"]["id"]: f for f in features}


def country_of(regions: dict[str, dict[str, Any]], region: str) -> str:
    """Return the ISO codes of the country that a region belongs to."""
    here: str | None = region
    while here is not None:
        properties = regions[here]["properties"]
        if codes := properties.get("iso3166-1:alpha2"):
            return "+".join(codes)
        here = properties.get("parent")
    return ""


def _download(url: str, path: Path) -> None:
    """Download a file. A part of a file never gets the final name."""
    path.parent.mkdir(exist_ok=True)
    part = path.with_name(path.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as answer, part.open("wb") as file:
        shutil.copyfileobj(answer, file)
        expected = answer.headers.get("Content-Length")
    if expected is not None and part.stat().st_size != int(expected):
        raise OSError(f"{url}: the connection was lost")
    part.replace(path)


# --- places ---------------------------------------------------------------------------------


def read_people(text: str) -> int | None:
    """Read a number of people, e.g., "12345", "12 345", or "12.345"."""
    digits = re.sub(r"(?<=\d)[\s.,'](?=\d{3}(?!\d))", "", text.strip())
    found = re.match(r"\d+", digits)
    return int(found.group()) if found else None


def size_of(kind: str, people: int | None) -> str | None:
    """Return the size of a town or city, or None if it is too small."""
    if people is None:
        return {"city": "mid_size", "town": "small_town"}.get(kind)
    if people >= 500_000:
        return "metropolitan"
    if people >= 50_000:
        return "mid_size"
    return "small_town" if people >= 5_000 else None


def _is_in_square(place: Place, other: Place) -> bool:
    """Whether the middle of a place is in the square of another one."""
    north, east = _degrees(other, other.side_m / 2)
    return (
        abs(place.latitude - other.latitude) <= north
        and abs(place.longitude - other.longitude) <= east
    )


def _degrees(place: Place, meters: float) -> tuple[float, float]:
    """Return a distance in degrees of latitude and longitude."""
    north = meters / 111_200.0
    return north, north / math.cos(math.radians(place.latitude))


def read_places(extract: Path) -> list[Place]:
    """Return the towns and cities in an extract, and the districts of larger cities."""
    towns, districts = [], []
    nodes = osmium.FileProcessor(str(extract), osmium.osm.NODE).with_filter(
        osmium.filter.KeyFilter("place")
    )
    for node in nodes:
        kind = node.tags["place"]
        name = node.tags.get("name")
        if name is None or kind not in SETTLEMENTS + DISTRICTS:
            continue
        people = read_people(node.tags.get("population", ""))
        spot = node.location.lat, node.location.lon
        if kind in DISTRICTS:
            districts.append(
                Place(node.id, name, "district", *spot, people, "small_town")
            )
        elif (size := size_of(kind, people)) is not None:
            towns.append(Place(node.id, name, "center", *spot, people, size))
    # the largest first, so that a place can only be a part of a larger one
    towns.sort(key=lambda p: (-p.side_m, -(p.people or 0), p.osm_id))
    places: list[Place] = []
    for town in towns:
        around = next((p.name for p in places if _is_in_square(town, p)), "")
        places.append(town._replace(part_of=around))
    cities = [p for p in places if p.size != "small_town" and not p.part_of]
    for district in sorted(districts):
        around = next((p.name for p in cities if _is_in_square(district, p)), "")
        if around:
            places.append(district._replace(part_of=around))
    return places


# --- streets --------------------------------------------------------------------------------


def is_street(tags: dict[str, str]) -> bool:
    """Whether a way is a street for cars."""
    return not NO_STREETS.search(tags["highway"]) and not any(
        key in tags and pattern.search(tags[key]) for key, pattern in WITHOUT.items()
    )


def _cell(latitude: float, longitude: float) -> tuple[int, int]:
    return math.floor(latitude / CELL_DEG), math.floor(longitude / CELL_DEG)


def _cells_around(place: Place) -> Iterator[tuple[int, int]]:
    """Return the cells that the square of a place and its surroundings touch."""
    north, east = _degrees(place, 1.02 * (place.side_m / 2 + BUFFER_M))
    low = _cell(place.latitude - north, place.longitude - east)
    high = _cell(place.latitude + north, place.longitude + east)
    return product(range(low[0], high[0] + 1), range(low[1], high[1] + 1))


def read_streets(extract: Path, places: Iterable[Place]) -> dict[int, list[Way]]:
    """Return the streets near each place, by the OpenStreetMap id of the place."""
    near: dict[tuple[int, int], list[int]] = defaultdict(list)
    for place in places:
        for cell in _cells_around(place):
            near[cell].append(place.osm_id)
    found: dict[int, list[Way]] = defaultdict(list)
    ways = (
        osmium.FileProcessor(str(extract), osmium.osm.NODE | osmium.osm.WAY)
        .with_locations()
        .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
        .with_filter(osmium.filter.KeyFilter("highway"))
    )
    for way in ways:
        tags = dict(way.tags)
        if not is_street(tags):
            continue
        # streets that leave the region have nodes without a location
        nodes = [(n.ref, n.lat, n.lon) for n in way.nodes if n.location.valid()]
        owners = {
            owner
            for cell in {_cell(lat, lon) for _, lat, lon in nodes}
            for owner in near.get(cell, ())
        }
        if owners and len(nodes) > 1:
            street = Way(
                way.id,
                {key: tags[key] for key in WAY_TAGS if key in tags},
                [ref for ref, _, _ in nodes],
                [(lat, lon) for _, lat, lon in nodes],
            )
            for owner in owners:
                found[owner].append(street)
    return found


# --- screening ------------------------------------------------------------------------------


def screen(place: Place, ways: list[Way]) -> dict[str, Any]:
    """Return the layout of a place, and a few measures."""
    data = {
        "place": {
            "latitude": place.latitude,
            "longitude": place.longitude,
            "side_m": place.side_m,
        },
        "buffer_m": BUFFER_M,
        "nodes": {
            ref: (*point, {})
            for way in ways
            for ref, point in zip(way.nodes, way.points, strict=True)
        },
        "ways": {way.osm_id: {"nodes": way.nodes, "tags": way.tags} for way in ways},
    }
    if len(ways) < 10:
        return {"streets": 0, "problem": "too few streets"}
    try:
        graph, center = real_graph(data)
        merged = merge_crossings(graph)
    except ValueError as error:  # e.g., no street in the square
        return {"streets": 0, "problem": str(error)}
    _, _, vectors = streets_in(merged, center, place.side_m)
    headings = headings_of(vectors)
    if len(headings) < MIN_STREETS:
        return {"streets": len(headings), "problem": "too few streets"}
    crossings, counts = crossings_in(merged, center, place.side_m)
    _, _, inner = streets_in(merged, center, SMALLER * place.side_m)
    return {
        "streets": len(headings),
        "crossings_per_km2": len(crossings) / (place.side_m / 1000.0) ** 2,
        "dead_ends": float((counts == 1).mean()),
        "four_way": float((counts == 4).mean()),
        **orientation(headings),
        "layout_smaller": orientation(headings_of(inner))["layout"],
    }


def _screen_all(
    pool: ProcessPoolExecutor, places: list[Place], streets: dict[int, list[Way]]
) -> Iterator[tuple[Place, dict[str, Any]]]:
    """Screen all places, a few at a time to save memory."""
    step = 8 * (os.cpu_count() or 1)
    for start in range(0, len(places), step):
        some = places[start : start + step]
        yield from zip(
            some,
            pool.map(screen, some, [streets.get(p.osm_id, []) for p in some]),
            strict=True,
        )
        print(f"  {start + len(some):,} of {len(places):,} places", flush=True)


def screen_region(
    pool: ProcessPoolExecutor, region: str, extract: Path, country: str, border: Any
) -> list[dict[str, Any]]:
    """Screen all places of a region."""
    places = read_places(extract)
    print(f"  {len(places):,} places, reading the streets", flush=True)
    streets = read_streets(extract, places)
    shapely.prepare(border)
    rows = []
    for place, result in _screen_all(pool, places, streets):
        north, east = _degrees(place, place.side_m / 2 + BUFFER_M)
        x, y = place.longitude, place.latitude
        square = shapely.box(x - east, y - north, x + east, y + north)
        rows.append(
            {"region": region, "country": country, "side_m": place.side_m}
            | place._asdict()
            | {"is_complete": bool(border.contains(square))}
            | result
        )
    return rows


def write_rows(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    """Write a CSV file. A part of a file never gets the final name."""
    part = path.with_name(path.name + ".part")
    with part.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: round(v, 6 if k in ("latitude", "longitude") else 4)
                    if isinstance(v, float)
                    else v
                    for k, v in row.items()
                }
            )
    part.replace(path)


def combine() -> list[dict[str, str]]:
    """
    Join the results of all regions. A place in several regions counts once, preferably
    where its square is complete.
    """
    best: dict[str, dict[str, str]] = {}
    for path in sorted(SCREENED.glob("*.csv")):
        with path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                known = best.get(row["osm_id"])
                if known is None or row["is_complete"] > known["is_complete"]:
                    best[row["osm_id"]] = row
    return list(best.values())


def print_summary(rows: list[dict[str, str]]) -> None:
    """Print how many places have each layout, and the names of the grids."""
    for kind, title in (("center", "Towns and cities"), ("district", "Districts")):
        chosen = [
            row
            for row in rows
            if row["kind"] == kind
            and not row["problem"]
            and row["is_complete"] == "True"
            and (kind == "district" or not row["part_of"])
        ]
        counts = Counter((row["size"], row["layout"]) for row in chosen)
        print(f"\n{title}: grid, mixed, irregular")
        for size in SIDES_M if kind == "center" else ("small_town",):
            numbers = [
                counts[size, layout] for layout in ("grid", "mixed", "irregular")
            ]
            label = f"  {size}: " if kind == "center" else "  "
            print(label + ", ".join(f"{n:,}" for n in numbers))
        grids = [row for row in chosen if row["layout"] == "grid"]
        grids.sort(key=lambda row: -float(row["orientation_order"]))
        for row in grids[:20]:
            place = f"{row['name']} ({row['part_of'] or row['region']})"
            print(f"    {place}, order {float(row['orientation_order']):.2f}")


def _read_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Screen towns and cities for street grids."
    )
    parser.add_argument("regions", nargs="*", help="e.g., cataluna sachsen")
    parser.add_argument("--list", metavar="REGION", help="show the parts of a region")
    return parser.parse_args()


def main() -> None:
    arguments = _read_arguments()
    EXTRACTS.mkdir(exist_ok=True)
    SCREENED.mkdir(exist_ok=True)
    regions = load_regions()
    if arguments.list:
        parts = [
            region
            for region, feature in regions.items()
            if feature["properties"].get("parent") == arguments.list
        ]
        print(" ".join(sorted(parts)) or f"{arguments.list} has no parts")
        return
    if unknown := [region for region in arguments.regions if region not in regions]:
        raise SystemExit(f"Unknown regions: {', '.join(unknown)}. See --list europe.")
    failed = []
    with ProcessPoolExecutor() as pool:
        for region in arguments.regions:
            name = region.replace("/", "_")
            result = SCREENED / f"{name}.csv"
            if result.exists():
                continue
            print(region, flush=True)
            extract = EXTRACTS / f"{name}.osm.pbf"
            try:
                if not extract.exists():
                    print("  downloading", flush=True)
                    _download(regions[region]["properties"]["urls"]["pbf"], extract)
            except OSError as error:
                failed.append(region)
                print(f"  failed: {error}")
                continue
            border = shapely.from_geojson(json.dumps(regions[region]["geometry"]))
            country = country_of(regions, region)
            write_rows(result, screen_region(pool, region, extract, country, border))
    rows = combine()
    write_rows(RESULT, rows)
    print_summary(rows)
    print(f"\nResult: {RESULT} ({len(rows):,} places)")
    if failed:
        print("Missing, run the script again later:", " ".join(failed))


if __name__ == "__main__":
    main()
