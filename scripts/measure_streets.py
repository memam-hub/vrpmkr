"""
Measure the streets of real places and of generated towns in the same way.

Reads the output of collect_reference_data.py. Every map becomes the same kind of graph,
and every number comes from the same function. Rules for both:

- Roads for cars without motorways and their ramps.
- Crossings less than 20 m apart count as one, as wide roads have several.
- Streets at a crossing are counted before the map is cut to the square.
- Both sides of a divided road count once. Two one-way roads in opposite directions are
  the two sides of one road if they are less than 40 m apart, of the same kind, and have
  the same name or number, or if OpenStreetMap says so. All others are separate streets,
  e.g., a pair of one-way streets. A person still has to check a sample.
- "share_feeding_tertiary" and "share_feeding_unclassified" are the parts of these roads
  that work as collectors, see feeding_streets. A person still has to check them.
- A street belongs to the square if its middle lies in it, a block if it lies in it
  completely.

Generated cities are 10 x 10 km, so large places are measured in 9 x 9 km, which leaves
streets around the square on both sides, and in 6 x 6 km. The results for the real places
are in tests/data/street_measures.csv. Data: (c) OpenStreetMap contributors, ODbL,
openstreetmap.org/copyright; (c) ESA WorldCover project / Contains modified Copernicus
Sentinel data (2021) processed by ESA WorldCover consortium, CC BY 4.0.

Install: pip install osmnx==2.2.0 rasterio scipy
Run:     python scripts/measure_streets.py reference_data  (takes about 10 minutes)
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import statistics
import sys
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise, product
from pathlib import Path
from typing import Any, NamedTuple

import networkx as nx
import numpy as np
import osmnx as ox
import rasterio
import shapely
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy.ndimage import uniform_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from vrpmkr import LandUse, RoadClass, StreetMap, TownStyle
from vrpmkr.towns import _Town

CELL_M = 10.0  # cells of the land cover
ox.settings.useful_tags_way += ["dual_carriageway"]
BUILT_UP, WATER = 50, 80  # classes of ESA WorldCover
SHAPE_STEPS = 10
# kinds of roads in OpenStreetMap, from main to local; all others count as "local"
KINDS = ("trunk", "primary", "secondary", "tertiary")
MAIN = KINDS[:3]
KIND_OF_CLASS = {
    RoadClass.ARTERIAL: "secondary",
    RoadClass.COUNTRY_ROAD: "secondary",
    RoadClass.COLLECTOR: "tertiary",
}
DIVIDED_ROAD_M = 40.0  # both sides of a divided road are at most this far apart


class Map(NamedTuple):
    """
    Streets around a square, in meters.

    Attributes:
        graph: The streets, with one edge per direction.
        center: Middle of the square.
        built_up: Whether each cell of the square is built-up land.
        land: Whether each cell of the square is land.
    """

    graph: nx.MultiDiGraph
    center: tuple[float, float]
    built_up: np.ndarray
    land: np.ndarray


def _simplified(graph: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """Join the pieces of streets, and count the streets at every node."""
    graph = ox.truncate.largest_component(graph, strongly=False)
    graph = ox.simplification.simplify_graph(graph)
    counts = ox.stats.count_streets_per_node(graph)
    nx.set_node_attributes(graph, counts, "street_count")
    return graph


def _is_dense(built: np.ndarray) -> np.ndarray:
    """Built-up land: at least a quarter of the 200 x 200 m around is built on."""
    share = uniform_filter(built.astype(float), size=round(200.0 / CELL_M))
    return np.asarray(share >= 0.25)


def real_graph(data: dict[str, Any]) -> tuple[nx.MultiDiGraph, tuple[float, float]]:
    """
    Return the streets of a place and its middle, in meters.

    Args:
        data: A place with its streets, as saved by collect_reference_data.py.
    """
    place = data["place"]
    elements: list[dict[str, Any]] = [
        {"type": "node", "id": int(i), "lat": lat, "lon": lon, "tags": tags}
        for i, (lat, lon, tags) in data["nodes"].items()
    ]
    elements += [
        {"type": "way", "id": int(i), **way}
        for i, way in data["ways"].items()
        if not way["tags"].get("highway", "").startswith("motorway")
    ]
    raw = ox.graph._create_graph([{"elements": elements}], bidirectional=False)
    graph = ox.projection.project_graph(raw)
    middle, _ = ox.projection.project_geometry(
        shapely.Point(place["longitude"], place["latitude"]),
        to_crs=graph.graph["crs"],
    )
    # OpenStreetMap gives whole streets, also where they leave the area
    reach = place["side_m"] / 2 + data["buffer_m"]
    area = shapely.box(
        middle.x - reach, middle.y - reach, middle.x + reach, middle.y + reach
    )
    graph = _simplified(ox.truncate.truncate_graph_polygon(graph, area))
    return graph, (middle.x, middle.y)


def real_map(streets: Path, side_m: float) -> Map:
    """Read a place, see collect_reference_data.py."""
    with gzip.open(streets, "rt", encoding="utf-8") as file:
        graph, center = real_graph(json.load(file))

    margin = 200.0  # for the share of built-up cells around
    n = round((side_m + 2 * margin) / CELL_M)
    cover = np.zeros((n, n), dtype="uint8")
    west, north = center[0] - n * CELL_M / 2, center[1] + n * CELL_M / 2
    land_file = streets.with_name(streets.name.replace("_streets.json.gz", "_land.tif"))
    with rasterio.open(land_file) as file:
        reproject(
            rasterio.band(file, 1),
            cover,
            dst_transform=from_origin(west, north, CELL_M, CELL_M),
            dst_crs=graph.graph["crs"],
            resampling=Resampling.nearest,
        )
    k = round(margin / CELL_M)
    inside = slice(k, -k), slice(k, -k)
    return Map(
        graph,
        center,
        _is_dense(cover == BUILT_UP)[inside],
        (cover != WATER)[inside],
    )


def generated_map(town: StreetMap, center: tuple[float, float], side_m: float) -> Map:
    """Convert a generated town."""
    graph = nx.MultiDiGraph(crs="EPSG:32632")
    for i, (x, y) in enumerate(town.crossings):
        graph.add_node(i, x=x, y=y)
    for i, s in enumerate(town.streets):
        if not s.road.allows_stops:  # a highway or its ramps
            continue
        bends = [(i, k) for k in range(len(s.bends))]
        for node, (x, y) in zip(bends, s.bends, strict=True):
            graph.add_node(node, x=x, y=y)
        kind = KIND_OF_CLASS.get(s.road, "residential")
        line = [s.start, *bends, s.end]
        for path in [line] if s.one_way else [line, line[::-1]]:
            for a, b in pairwise(path):
                length = math.dist(_position(graph, a), _position(graph, b))
                graph.add_edge(
                    a, b, osmid=i, highway=kind, oneway=s.one_way, length=length
                )
    graph.remove_nodes_from([node for node, d in dict(graph.degree).items() if d == 0])
    n = round(side_m / CELL_M)
    built = [
        shapely.Polygon(block.outline)
        for block in town.blocks()
        if block.land_use != LandUse.FARMLAND
        # large parks do not count as built-up in real places either
        and not (
            block.land_use == LandUse.OPEN_SPACE
            and shapely.Polygon(block.outline).area > 40_000.0
        )
    ]
    corner = center[0] - side_m / 2, center[1] + side_m / 2
    built_up = rasterize(built, (n, n), transform=from_origin(*corner, CELL_M, CELL_M))
    return Map(_simplified(graph), center, built_up > 0, np.ones((n, n), dtype=bool))


def _position(graph: nx.MultiDiGraph, node: Any) -> tuple[float, float]:
    """Return the coordinates of a node."""
    return graph.nodes[node]["x"], graph.nodes[node]["y"]


def orientation(headings: np.ndarray) -> dict[str, Any]:
    """
    Return the orientation order of Boeing (2019), and the shares of streets along the two
    axes that fit best, within 15 degrees. Both decide the layout.
    """
    both = np.concatenate([headings, headings + 180.0]) % 360.0
    bins = np.bincount(((both + 5.0) % 360.0 // 10.0).astype(int), minlength=36)
    shares = bins[bins > 0] / len(both)
    entropy = -float((shares * np.log(shares)).sum())
    grid, most = math.log(4), math.log(36)
    order = 1.0 - ((entropy - grid) / (most - grid)) ** 2
    best = (0.0, 0.0)
    for turn in range(90):
        first, second = (
            float((np.abs((headings - axis + 90.0) % 180.0 - 90.0) <= 15.0).mean())
            for axis in (turn, turn + 90)
        )
        if first + second > best[0] + 1.0e-12:
            best = first + second, min(first, second)
    layout = "mixed"
    if order >= 0.45 and best[0] >= 0.7 and best[1] >= 0.2:
        layout = "grid"
    elif order <= 0.15:
        layout = "irregular"
    return {
        "layout": layout,
        "orientation_order": order,
        "on_two_axes": best[0],
        "on_weaker_axis": best[1],
    }


def kind_of_road(highway: str | list[str]) -> str:
    """Return the most important kind of road in a "highway" tag of OpenStreetMap."""
    tags = [highway] if isinstance(highway, str) else highway
    kinds = {tag.removesuffix("_link") for tag in tags}
    return next((kind for kind in KINDS if kind in kinds), "local")


def _is_one_road(edges: Any, i: int, j: int) -> bool:
    """Whether two streets next to each other are the sides of one divided road."""

    def _values(k: int, tag: str) -> set[str]:
        value = edges[tag].iloc[k] if tag in edges else None
        if isinstance(value, list):
            return set(value)
        return {value} if isinstance(value, str) else set()

    return any("yes" in _values(k, "dual_carriageway") for k in (i, j)) or any(
        _values(i, tag) & _values(j, tag) for tag in ("name", "ref")
    )


def one_way_share(edges: Any, chosen: np.ndarray) -> float:
    """Return the share of one-way streets in the length of local streets."""
    is_local = np.array(
        [kind_of_road(highway) == "local" for highway in edges["highway"]]
    )
    is_one_way = np.array([value is True for value in edges["oneway"]])
    # a street for both directions has two edges
    length = edges.geometry.length.to_numpy() * np.where(is_one_way, 1.0, 0.5)
    chosen = chosen & is_local
    return float(length[chosen & is_one_way].sum() / length[chosen].sum())


def _pieces(
    edges: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Cut all streets into pieces of about 10 m. Return their middles, lengths, kinds,
    weights, the number of the street, and their direction (unit vectors). In the weights, both directions of a street
    count once, also on divided roads.
    """
    points, lengths, kinds, one_way, headings = [], [], [], [], []
    for line, highway, is_one_way in zip(
        edges.geometry, edges["highway"], edges["oneway"], strict=True
    ):
        n = max(1, round(line.length / 10.0))
        at = (np.arange(n) + 0.5) * line.length / n
        here = shapely.get_coordinates(shapely.line_interpolate_point(line, at))
        ahead = shapely.get_coordinates(shapely.line_interpolate_point(line, at + 1.0))
        back = shapely.get_coordinates(
            shapely.line_interpolate_point(line, np.maximum(at - 1.0, 0.0))
        )
        way = ahead - back
        points.append(here)
        headings.append(way / np.maximum(np.hypot(*way.T), 1.0e-9)[:, None])
        lengths.append(np.full(n, line.length / n))
        kinds.append(np.full(n, [*KINDS, "local"].index(kind_of_road(highway))))
        one_way.append(np.full(n, is_one_way is True))
    p, h = np.concatenate(points), np.concatenate(headings)
    k, single = np.concatenate(kinds), np.concatenate(one_way)
    owners = np.repeat(np.arange(len(lengths)), [len(piece) for piece in lengths])
    weight = np.where(single, 1.0, 0.5)
    # a one-way main road next to one in the other direction is half of a divided road
    main = np.flatnonzero(single & (k < len(KINDS)))
    if len(main):
        tree = shapely.STRtree(shapely.points(p[main]))
        a, b = tree.query(
            shapely.points(p[main]), predicate="dwithin", distance=DIVIDED_ROAD_M
        )
        opposite = (h[main[a]] * h[main[b]]).sum(axis=1) < -0.9
        same = k[main[a]] == k[main[b]]
        i, j = owners[main[a]], owners[main[b]]
        is_one_road = {
            pair: _is_one_road(edges, *pair)
            for pair in set(zip(i[opposite & same], j[opposite & same], strict=True))
        }
        verified = [is_one_road.get(pair, False) for pair in zip(i, j, strict=True)]
        weight[main[np.unique(a[np.array(verified) & opposite & same])]] = 0.5
    return p, np.concatenate(lengths), k, weight, owners, h


def ring_shape(
    points: np.ndarray, ways: np.ndarray, km: np.ndarray, side: float
) -> Any:
    """
    Return how much streets follow rings around a center: 1 if all of them run along or
    across a ring, 0 for random directions, and -1 if all run at 45 degrees to the rings.

    Args:
        points: Middle of each piece of a street, relative to the middle of the square.
        ways: Its direction (unit vector).
        km: Its length.
        side: Side length of the square (m). In small places, the streets from 100 to
            800 m around the middle count. In large ones, those from 100 to 1,500 m
            around the center within 500 m that gives the largest value.
    """
    reach, steps = (
        (1_500.0, (-500, -250, 0, 250, 500)) if side > 4_000.0 else (800.0, (0,))
    )
    best = None
    for center in product(steps, repeat=2):
        away = points - center
        gap = np.hypot(*away.T)
        near = (gap > 100.0) & (gap < reach)
        if km[near].sum() == 0.0:
            continue
        angle = np.arctan2(ways[near, 1], ways[near, 0])
        angle -= np.arctan2(away[near, 1], away[near, 0])
        value = float((km[near] * np.cos(4 * angle)).sum() / km[near].sum())
        best = value if best is None else max(best, value)
    return best


def feeding_streets(edges: Any, tag: str) -> list[set[int]]:
    """
    Return the streets with a "highway" tag that work as collectors, as groups of edge
    numbers: a connected group, cut at main roads, that reaches a main road and that at
    least three local streets join.
    """
    kinds = [kind_of_road(highway) for highway in edges["highway"]]
    is_tagged = [
        tag in ([highway] if isinstance(highway, str) else highway) and kind not in MAIN
        for highway, kind in zip(edges["highway"], kinds, strict=True)
    ]
    ends = [(u, v) for u, v, _ in edges.index]
    at_main = {
        n for e, kind in zip(ends, kinds, strict=True) if kind in MAIN for n in e
    }
    local: dict[Any, set[Any]] = {}
    for (u, v), tagged, kind in zip(ends, is_tagged, kinds, strict=True):
        if not tagged and kind not in MAIN:
            local.setdefault(u, set()).add(v)
            local.setdefault(v, set()).add(u)
    groups = nx.Graph()
    for i, ((u, v), tagged) in enumerate(zip(ends, is_tagged, strict=True)):
        if tagged:
            groups.add_node(("street", i))
            for node in {u, v} - at_main:
                groups.add_edge(("street", i), ("node", node))
    found = []
    for group in nx.connected_components(groups):
        streets = {i for name, i in group if name == "street"}
        nodes = {node for i in streets for node in ends[i]}
        joining = {(n, m) for n in nodes - at_main for m in local.get(n, set()) - nodes}
        if nodes & at_main and len(joining) >= 3:
            found.append(streets)
    return found


def _spacing_of(
    lines: list[Any], center: tuple[float, float], side: float
) -> list[float]:
    """Distances between main roads along straight lines in four directions."""
    if not lines:
        return []
    network = shapely.union_all(lines)
    box = shapely.box(*(c - side / 2 for c in center), *(c + side / 2 for c in center))
    gaps = []
    for angle in (0, 45, 90, 135):
        ux, uy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        for k in range(-4, 5):
            x, y = center[0] - uy * k * side / 10, center[1] + ux * k * side / 10
            cut = shapely.LineString(
                [(x - side * ux, y - side * uy), (x + side * ux, y + side * uy)]
            ).intersection(box)
            met = shapely.get_coordinates(
                shapely.points(shapely.get_coordinates(cut.intersection(network)))
            )
            along = sorted(float((px - x) * ux + (py - y) * uy) for px, py in met)
            corridors: list[float] = []
            for d in along:  # both sides of a divided road are one
                if not corridors or d - corridors[-1] > 50.0:
                    corridors.append(d)
            gaps += [b - a for a, b in pairwise(corridors)]
    return gaps


def _in_square(
    points: np.ndarray, center: tuple[float, float], side: float
) -> np.ndarray:
    """Whether each point lies in the square."""
    return np.asarray((np.abs(points - center) <= side / 2).all(axis=1))


def _cells(
    points: np.ndarray, center: tuple[float, float], side: float, mask: np.ndarray
) -> np.ndarray:
    """Look up the cells of points in the square."""
    n = mask.shape[0]
    column = ((points[:, 0] - center[0] + side / 2) / CELL_M).astype(int)
    row = ((center[1] + side / 2 - points[:, 1]) / CELL_M).astype(int)
    return np.asarray(mask[np.clip(row, 0, n - 1), np.clip(column, 0, n - 1)])


def detours(m: Map, side: float, seed: int = 0, pairs: int = 40) -> dict[str, Any]:
    """
    Compare the shortest legal way with the straight line, for random pairs of places on
    land, at most 50 m from a street, in both directions, and for three distances.
    """
    edges = ox.convert.graph_to_gdfs(m.graph, nodes=False)
    lines = edges.geometry.to_numpy()
    index = {node: i for i, node in enumerate(m.graph.nodes)}
    start = np.array([index[u] for u, _, _ in edges.index])
    end = np.array([index[v] for _, v, _ in edges.index])
    lengths = shapely.length(lines)
    order = np.lexsort((lengths, end, start))
    first = np.ones(len(order), dtype=bool)
    first[1:] = (np.diff(start[order]) != 0) | (np.diff(end[order]) != 0)
    keep = order[first]  # the shortest of parallel streets
    shape = (len(index), len(index))
    matrix = csr_matrix((lengths[keep], (start[keep], end[keep])), shape=shape)
    tree = shapely.STRtree(lines)
    rng = np.random.default_rng(seed)
    bands = [(0.1, 0.3), (0.3, 0.6), (0.6, 1.0)]
    chosen: list[list[tuple[Any, Any]]] = [[], [], []]
    for _ in range(100_000):
        if all(len(band) >= pairs for band in chosen):
            break
        spots = np.asarray(m.center) + rng.uniform(-side / 2, side / 2, (2, 2))
        share = float(np.hypot(*(spots[0] - spots[1]))) / side
        k = next((k for k, (lo, hi) in enumerate(bands) if lo <= share < hi), None)
        if k is None or len(chosen[k]) >= pairs:
            continue
        if not _cells(spots, m.center, side, m.land).all():
            continue
        points = shapely.points(spots)
        near, away = tree.query_nearest(points, return_distance=True, all_matches=True)
        if away.max() > 50.0:
            continue
        first_on, second_on = (near[1][near[0] == j] for j in (0, 1))
        chosen[k].append(((points[0], first_on), (points[1], second_on)))
    ratios: list[list[float]] = [[], [], []]
    unreachable = 0
    asymmetry = []
    for k, band in enumerate(chosen):
        for a, b in band:
            found = []
            for (p, on_p), (q, on_q) in ((a, b), (b, a)):
                at_p = shapely.line_locate_point(lines[on_p], p)
                at_q = shapely.line_locate_point(lines[on_q], q)
                away = dijkstra(matrix, indices=end[on_p])
                total = (
                    (lengths[on_p] - at_p)[:, None] + away[:, start[on_q]] + at_q[None]
                ).min()
                for i, x in zip(on_p, at_p, strict=True):  # both on the same street
                    for j, y in zip(on_q, at_q, strict=True):
                        if i == j and y >= x:
                            total = min(total, y - x)
                ends = [
                    shapely.line_interpolate_point(lines[on[0]], at[0])
                    for on, at in ((on_p, at_p), (on_q, at_q))
                ]
                straight = ends[0].distance(ends[1])
                if math.isfinite(total) and straight > 1.0:
                    found.append(float(total) / straight)
                else:
                    unreachable += 1
            ratios[k] += found
            if len(found) == 2:
                asymmetry.append(abs(found[0] / found[1] - 1.0))
    every = [ratio for band in ratios for ratio in band]
    return {
        "detour_median": statistics.median(every),
        "detour_p90": float(np.percentile(every, 90)),
        **{
            f"detour_{name}": statistics.median(r) if r else None
            for name, r in zip(("short", "medium", "long"), ratios, strict=True)
        },
        "detour_asymmetry": statistics.median(asymmetry),
        "trips": len(every),
        "unreachable": unreachable,
    }


def block_shapes(lines: Iterable[Any], area: Any) -> dict[str, Any]:
    """Count the blocks by shape: their area relative to the smallest circle around."""
    blocks = shapely.get_parts(shapely.polygonize([shapely.union_all(list(lines))]))
    blocks = blocks[shapely.covered_by(blocks, area)]
    areas = shapely.area(blocks)
    shapes = areas / (math.pi * shapely.minimum_bounding_radius(blocks) ** 2)
    found: dict[str, Any] = {
        "block_area_median_m2": float(np.median(areas[areas >= 1_000.0])),
        "blocks_cover": float(areas.sum() / area.area),
    }
    for name, low, high in (("small", 1e3, 1e4), ("large", 1e4, 1e5)):
        fits = (areas >= low) & (areas < high)
        steps = np.minimum((shapes[fits] * SHAPE_STEPS).astype(int), SHAPE_STEPS - 1)
        counts = np.bincount(steps, minlength=SHAPE_STEPS)
        found[f"blocks_{name}"] = " ".join(map(str, counts))
        found[f"block_shape_{name}"] = (
            float(np.median(shapes[fits])) if fits.any() else None
        )
    return found


def merge_crossings(graph: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """Join crossings that are less than 20 m apart."""
    return ox.simplification.consolidate_intersections(
        graph, tolerance=10, rebuild_graph=True, dead_ends=True
    )


def crossings_in(
    merged: nx.MultiDiGraph, center: tuple[float, float], side_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the crossings with at least three streets in a square, and the number of streets
    at each of them and at each dead end.
    """
    nodes = [
        (d["x"], d["y"], d.get("street_count") or 0) for _, d in merged.nodes(data=True)
    ]
    table = np.array(nodes, dtype=float)
    table = table[(table[:, 2] > 0) & (table[:, 2] != 2)]  # 2 is a bend, not a crossing
    table = table[_in_square(table[:, :2], center, side_m)]
    counts = table[:, 2]
    return table[counts >= 3][:, :2], counts


def streets_in(
    merged: nx.MultiDiGraph, center: tuple[float, float], side_m: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return all streets, and for those with their middle in a square, their lengths and
    the vectors from one end to the other.
    """
    streets = ox.convert.graph_to_gdfs(ox.convert.to_undirected(merged), nodes=False)
    lines = streets.geometry.to_numpy()
    middles = shapely.get_coordinates(
        shapely.line_interpolate_point(lines, 0.5, normalized=True)
    )
    inside = lines[_in_square(middles, center, side_m)]
    a = shapely.get_coordinates(shapely.get_point(inside, 0))
    b = shapely.get_coordinates(shapely.get_point(inside, -1))
    return lines, shapely.length(inside), b - a


def headings_of(ways: np.ndarray) -> np.ndarray:
    """Return the headings (0 to 180 degrees) of streets, without closed loops."""
    straight = np.hypot(*ways.T) > 1.0
    return np.asarray(np.degrees(np.arctan2(*ways[straight].T)) % 180.0)


def _ratio(part: np.ndarray, whole: np.ndarray) -> float | None:
    """Return the share of a part in the length of all, or None if there is nothing."""
    return float(part.sum() / whole.sum()) if whole.sum() > 0.0 else None


def measure(
    m: Map, side_m: float, merged: nx.MultiDiGraph | None = None
) -> dict[str, Any]:
    """Return all measures for the square with the given side."""
    if merged is None:
        merged = merge_crossings(m.graph)
    crossings, counts = crossings_in(merged, m.center, side_m)
    lines, lengths, vectors = streets_in(merged, m.center, side_m)
    direct = np.hypot(*vectors.T)
    straight = direct > 1.0

    edges = ox.convert.graph_to_gdfs(m.graph, nodes=False)
    points, piece, kind, weight, owner, ways = _pieces(edges)
    is_in = _in_square(points, m.center, side_m)
    km = piece * weight / 1000.0
    on_built = is_in & _cells(points, m.center, side_m, m.built_up)
    cell_km2 = (CELL_M / 1000.0) ** 2
    land_km2, built_km2 = m.land.sum() * cell_km2, m.built_up.sum() * cell_km2
    total = km[is_in].sum()
    # one-way roads that are not a side of a divided road
    is_one_way = np.array([value is True for value in edges["oneway"]])[owner]
    single = is_in & is_one_way & (weight == 1.0)
    is_main, is_tertiary = kind < len(MAIN), kind == len(MAIN)
    divided = is_in & is_one_way & (weight == 0.5) & is_main
    share = {
        name: float(km[is_in & (kind == i)].sum() / total)
        for i, name in enumerate([*KINDS, "local"])
    }
    halfway = shapely.get_coordinates(
        shapely.line_interpolate_point(edges.geometry.to_numpy(), 0.5, normalized=True)
    )
    one_way = one_way_share(edges, _in_square(halfway, m.center, side_m))
    for tag in ("tertiary", "unclassified"):
        length = 0.0
        for group in feeding_streets(edges, tag):
            part = is_in & np.isin(owner, list(group))
            # a road between settlements is not a collector
            if km[part & on_built].sum() >= 0.5 * km[part].sum():
                length += float(km[part].sum())
        share[f"feeding_{tag}"] = length / float(total)
    kinds = [kind_of_road(h) for h in edges["highway"]]
    geometry = edges.geometry.to_numpy()
    main = [g for g, k in zip(geometry, kinds, strict=True) if k in MAIN]
    wide = [g for g, k in zip(geometry, kinds, strict=True) if k in KINDS]
    square = shapely.box(
        *(c - side_m / 2 for c in m.center), *(c + side_m / 2 for c in m.center)
    )
    gaps = _spacing_of(main, m.center, side_m)
    gaps_with_tertiary = _spacing_of(wide, m.center, side_m)
    return {
        "side_m": side_m,
        "nodes": len(counts),
        "streets_per_node": float(counts.mean()),
        "dead_ends": float((counts == 1).mean()),
        "four_way": float((counts == 4).mean()),
        "median_length_m": float(np.median(lengths)),
        "circuity": float(lengths[straight].sum() / direct[straight].sum()),
        "water": float(1.0 - m.land.mean()),
        "built_up": float(m.built_up.mean()),
        "crossings_per_km2": len(crossings) / land_km2,
        "crossings_per_built_km2": float(
            _cells(crossings, m.center, side_m, m.built_up).sum() / built_km2
        ),
        "km_per_km2": float(total / land_km2),
        "km_per_built_km2": float(km[on_built].sum() / built_km2),
        **orientation(headings_of(vectors)),
        **{f"share_{name}": value for name, value in share.items()},
        "km": float(total),
        "one_way_local": one_way,
        "one_way_tertiary": _ratio(km[single & is_tertiary], km[is_in & is_tertiary]),
        "one_way_main": _ratio(km[single & is_main], km[is_in & is_main]),
        "divided_main": _ratio(km[divided], km[is_in & is_main]),
        "rings_main": ring_shape(
            (points - m.center)[is_main], ways[is_main], km[is_main], side_m
        ),
        "rings_other": ring_shape(
            (points - m.center)[~is_main], ways[~is_main], km[~is_main], side_m
        ),
        "main_road_gap_m": statistics.median(gaps) if gaps else None,
        "main_road_gaps": len(gaps),
        "gap_with_tertiary_m": (
            statistics.median(gaps_with_tertiary) if gaps_with_tertiary else None
        ),
        **block_shapes(lines, square),
        **detours(m, side_m),
    }


# style, largest and smaller squares, seeds that were not used to choose the settings
GENERATED = [
    ("small_town", (1_600.0,), range(601, 621)),
    ("grid_city", (9_000.0, 6_000.0), range(601, 611)),
    ("old_town", (9_000.0, 6_000.0), range(601, 611)),
]


def measure_real(streets: Path) -> list[dict[str, Any]]:
    """Measure a place, in one or two squares."""
    with gzip.open(streets, "rt", encoding="utf-8") as file:
        place = json.load(file)["place"]
    side = place["side_m"]
    sides = (9_000.0, 6_000.0) if side >= 10_000.0 else (side,)
    head = {"source": "real", "name": place["name"]}
    return _measure_squares(real_map(streets, sides[0]), sides, head)


def measure_generated(
    name: str, sides: tuple[float, ...], seed: int
) -> list[dict[str, Any]]:
    """Measure a generated town. The square is around the center of a small town."""
    style: TownStyle = getattr(TownStyle, name)()
    center = style.side_m / 2, style.side_m / 2
    if style.town_radius_m is not None:
        center = _Town(style, seed).center
    head = {"source": "generated", "name": f"{name}-{seed}"}
    town = generated_map(style.make_map(seed), center, sides[0])
    return _measure_squares(town, sides, head)


def _measure_squares(
    m: Map, sides: tuple[float, ...], head: dict[str, str]
) -> list[dict[str, Any]]:
    merged = merge_crossings(m.graph)  # takes the longest
    rows = []
    for side in sides:
        margin = (len(m.land) - round(side / CELL_M)) // 2
        cells = slice(margin, len(m.land) - margin)
        part = m._replace(built_up=m.built_up[cells, cells], land=m.land[cells, cells])
        rows.append(head | measure(part, side, merged))
    return rows


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/measure_streets.py FOLDER")
    places = sorted(Path(sys.argv[1]).glob("*_streets.json.gz"))
    if not places:
        raise SystemExit(f"No places in {sys.argv[1]}, see collect_reference_data.py")
    rows = []
    with ProcessPoolExecutor() as pool:
        jobs = [pool.submit(measure_real, path) for path in places]
        jobs += [
            pool.submit(measure_generated, name, sides, seed)
            for name, sides, seeds in GENERATED
            for seed in seeds
        ]
        for job in jobs:
            rows += job.result()
            print(rows[-1]["name"], flush=True)
    path = Path("street_measures.csv")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}
            )
    print(f"Results: {path.resolve()}")


if __name__ == "__main__":
    main()
