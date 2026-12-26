"""
Collect the raw data for comparing generated towns with real places.

Put this script next to reference_cities.csv, in the folder where
measure_reference_cities.py was run: the street data in the folder "cache" is used again
instead of being downloaded. The script collects

1. for every place in reference_cities.csv, in EXTRA_PLACES, and in drawn_places.csv (if
   it exists, with the same columns): all streets for cars in the square and 500 m
   around it, and the land cover in 10 m cells,
2. all 1 km cells in Europe with at least 300 people, to find towns and cities.

It measures nothing. The result is reference_data.zip. If something fails, the script
says so and goes on with the rest: just run it again, it skips what it already has.

Sources:
- Streets: (c) OpenStreetMap contributors, ODbL, openstreetmap.org/copyright
- Land cover: (c) ESA WorldCover project / Contains modified Copernicus Sentinel data
  (2021) processed by ESA WorldCover consortium, CC BY 4.0
- People: GHS-POP R2023A, European Commission, Joint Research Centre, CC BY 4.0

Install: pip install osmnx rasterio
Run:     python collect_reference_data.py
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import shutil
import unicodedata
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import osmnx as ox
import rasterio
from osmnx import _overpass
from rasterio.merge import merge
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

MEASURED_PLACES = Path("reference_cities.csv")
DRAWN_PLACES = Path("drawn_places.csv")
OUT_DIR = Path("reference_data")

BUFFER_M = 500.0  # OSMnx downloads this much around every square
LAND_COVER = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
    "ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
)
PEOPLE_NAME = "GHS_POP_E2020_GLOBE_R2023A_54009_1000_V1_0"
PEOPLE = (
    "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_POP_GLOBE_R2023A/"
    f"GHS_POP_E2020_GLOBE_R2023A_54009_1000/V1-0/{PEOPLE_NAME}.zip"
)
EUROPE = (-25.0, 34.0, 45.0, 72.0)  # west, south, east, north (degrees)
MIN_PEOPLE_PER_CELL = 300.0

WAY_TAGS = (
    "highway", "oneway", "junction", "layer", "bridge", "tunnel", "maxspeed", "access",
    "vehicle", "motor_vehicle", "motorcar", "dual_carriageway", "lanes", "name", "ref",
)  # fmt: skip
NODE_TAGS = ("highway", "barrier", "access", "motor_vehicle")


class Place(NamedTuple):
    """A square whose streets and land cover are collected."""

    name: str
    latitude: float
    longitude: float
    side_m: float

    @property
    def file_name(self) -> str:
        """The name in plain letters."""
        ascii_name = unicodedata.normalize("NFKD", self.name).encode("ascii", "ignore")
        letters = (c if c.isalnum() else " " for c in ascii_name.decode().lower())
        return "_".join("".join(letters).split())


EXTRA_PLACES = [
    # large cities with a street grid
    Place("Denver", 39.7392, -104.9849, 10_000.0),
    Place("Edmonton", 53.5462, -113.4912, 10_000.0),
    Place("Calgary", 51.0456, -114.0575, 10_000.0),
    # planned centers and districts in Europe, only to compare
    Place("Freudenstadt", 48.4636, 8.4111, 1_600.0),
    Place("Marienberg", 50.6510, 13.1640, 1_600.0),
    Place("Mannheim", 49.4875, 8.4660, 4_000.0),
    Place("Barcelona (Eixample)", 41.3960, 2.1630, 1_600.0),
    Place("Madrid (Salamanca)", 40.4270, -3.6806, 1_600.0),
    Place("Turin (San Salvario)", 45.0550, 7.6802, 1_600.0),
    Place("Milan (Acquabella)", 45.4681, 9.2281, 1_600.0),
    Place("Athens (Kallithea)", 37.9560, 23.7034, 1_600.0),
    Place("Leipzig (Suedvorstadt)", 51.3225, 12.3746, 1_600.0),
    Place("Chisinau (center)", 47.0269, 28.8356, 1_600.0),
]


def read_places() -> list[Place]:
    """Return all places, without repeating a name."""
    if not MEASURED_PLACES.exists():
        raise SystemExit(f"{MEASURED_PLACES} is missing: run this script next to it.")
    places = []
    for path in (MEASURED_PLACES, DRAWN_PLACES):
        if path.exists():
            with path.open(newline="", encoding="utf-8") as file:
                places += [
                    Place(
                        row["city"],
                        float(row["latitude"]),
                        float(row["longitude"]),
                        float(row["side_m"]),
                    )
                    for row in csv.DictReader(file)
                ]
    return list({p.name: p for p in [*places, *EXTRA_PLACES]}.values())


def save_streets(place: Place, path: Path) -> str:
    """Save the streets for cars as OpenStreetMap ways and nodes."""
    # the same request as in measure_reference_cities.py, so that OSMnx finds it in
    # its cache; its public functions cut off the 500 m around the square
    box = ox.utils_geo.bbox_from_point(
        (place.latitude, place.longitude), dist=place.side_m / 2
    )
    square, crs = ox.projection.project_geometry(ox.utils_geo.bbox_to_poly(box))
    area, _ = ox.projection.project_geometry(
        square.buffer(BUFFER_M), crs=crs, to_latlong=True
    )
    nodes: dict[int, list[Any]] = {}
    ways: dict[int, dict[str, Any]] = {}
    dates = set()
    for answer in _overpass._download_overpass_network(area, "drive", None):
        if "remark" in answer:  # e.g., the server ran out of time
            raise ValueError(answer["remark"])
        dates.add(answer.get("osm3s", {}).get("timestamp_osm_base", "unknown"))
        for element in answer["elements"]:
            known = NODE_TAGS if element["type"] == "node" else WAY_TAGS
            tags = {k: v for k, v in element.get("tags", {}).items() if k in known}
            if element["type"] == "node":
                nodes[element["id"]] = [element["lat"], element["lon"], tags]
            elif element["type"] == "way":
                ways[element["id"]] = {"nodes": element["nodes"], "tags": tags}
    if not ways:
        raise ValueError("no streets found")
    data = {
        "place": place._asdict(),
        "buffer_m": BUFFER_M,
        "osm_dates": sorted(dates),
        "osmnx_version": ox.__version__,
        "nodes": nodes,
        "ways": ways,
    }
    with gzip.open(path, "wt", encoding="utf-8") as file:
        json.dump(data, file, separators=(",", ":"))
    return f"{len(ways):,} ways, OpenStreetMap of {', '.join(sorted(dates))}"


def tile_names(west: float, south: float, east: float, north: float) -> list[str]:
    """Return the names of the land cover tiles (3 x 3 degrees) in an area."""
    names = []
    for lat in range(3 * math.floor(south / 3), math.ceil(north), 3):
        for lon in range(3 * math.floor(west / 3), math.ceil(east), 3):
            north_south = f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}"
            names.append(f"{north_south}{'E' if lon >= 0 else 'W'}{abs(lon):03d}")
    return names


def save_land_cover(place: Place, path: Path) -> str:
    """Save the land cover of the square and 500 m around it."""
    west, south, east, north = ox.utils_geo.bbox_from_point(
        (place.latitude, place.longitude), dist=place.side_m / 2 + BUFFER_M
    )
    urls = [LAND_COVER.format(tile=t) for t in tile_names(west, south, east, north)]
    # read only the part that is needed, not the whole tile
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        cells, transform = merge(urls, bounds=(west, south, east, north))
    if not cells.any():
        raise ValueError("no land cover found")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=cells.shape[1],
        width=cells.shape[2],
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=transform,
        compress="deflate",
    ) as file:
        file.write(cells[0].astype("uint8"), 1)
    built_up, water = (cells == 50).mean(), (cells == 80).mean()
    return f"land cover: {built_up:.0%} built up, {water:.0%} water"


def save_people(path: Path) -> str:
    """Save all cells in Europe with enough people."""
    archive = Path(f"{PEOPLE_NAME}.zip")
    if not archive.exists():
        print("  downloading 307 MB, this takes some minutes", flush=True)
        part = archive.with_suffix(".part")
        with urllib.request.urlopen(PEOPLE, timeout=60) as answer, part.open("wb") as f:
            shutil.copyfileobj(answer, f)
        if not zipfile.is_zipfile(part):  # e.g., a page that says "not available"
            part.unlink()
            raise ValueError("the server did not send the file")
        part.rename(archive)
    with rasterio.open(f"/vsizip/{archive}/{PEOPLE_NAME}.tif") as file:
        area = transform_bounds("EPSG:4326", file.crs, *EUROPE, densify_pts=101)
        window = from_bounds(*area, file.transform).round_offsets().round_lengths()
        cells = file.read(1, window=window)
        rows, columns = np.nonzero(cells >= MIN_PEOPLE_PER_CELL)
        np.savez_compressed(
            path,
            row=rows.astype("int32"),
            column=columns.astype("int32"),
            people=cells[rows, columns].astype("float32"),
            transform=np.array(file.window_transform(window)[:6]),
            crs=file.crs.to_wkt(),
            shape=np.array(cells.shape),
        )
    return f"{len(rows):,} cells with at least {MIN_PEOPLE_PER_CELL:.0f} people"


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    jobs: list[tuple[str, Any, tuple[Any, ...]]] = []
    for place in read_places():
        streets = OUT_DIR / f"{place.file_name}_streets.json.gz"
        land = OUT_DIR / f"{place.file_name}_land.tif"
        jobs.append((f"{place.name}, streets", save_streets, (place, streets)))
        jobs.append((f"{place.name}, land cover", save_land_cover, (place, land)))
    jobs.append(("People", save_people, (OUT_DIR / "people.npz",)))
    failed = []
    for name, save, arguments in jobs:
        path: Path = arguments[-1]
        if path.exists():
            continue
        print(name, flush=True)
        try:
            print(f"  {save(*arguments)}")
        except (OSError, ValueError, rasterio.errors.RasterioError) as error:
            path.unlink(missing_ok=True)
            failed.append(name)
            print(f"  failed: {error}")
    shutil.copy(MEASURED_PLACES, OUT_DIR)
    shutil.make_archive(str(OUT_DIR), "zip", OUT_DIR)
    size_mb = Path(f"{OUT_DIR}.zip").stat().st_size / 1e6
    print(f"\nResult: {OUT_DIR}.zip ({size_mb:.0f} MB)")
    if failed:
        print("Missing, run the script again later:", "; ".join(failed))
    if "People" in failed:
        print(f"Or download {PEOPLE}\nin a browser, and put the zip file here.")


if __name__ == "__main__":
    main()
