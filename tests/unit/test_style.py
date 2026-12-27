"""The colors and markers of all plots."""

import re
from pathlib import Path

import vrpmkr
from vrpmkr import LandUse, RoadClass, style

PLACES = (style.DEPOT, style.STATION, style.STOP, style.PICKUP, style.DELIVERY)
FREIGHT = (style.PICKUP, style.DELIVERY, style.PICKUP_AND_DELIVERY)


def test_every_land_use_and_road_has_a_color() -> None:
    assert set(style.LAND_USE_COLORS) == {str(use) for use in LandUse}
    assert set(style.ROAD_LINES) == {str(road) for road in RoadClass}


def test_routes_and_places_do_not_share_a_color() -> None:
    assert not {mark.color for mark in PLACES} & set(style.ROUTE_COLORS)
    assert len(set(style.ROUTE_COLORS)) == len(style.ROUTE_COLORS)


def test_places_in_one_plot_differ_in_marker_and_not_only_in_color() -> None:
    rides = [m.marker for m in PLACES if m is not style.STOP]
    assert len(set(rides)) == len(rides)


def test_colors_are_only_set_in_the_style_module() -> None:
    color = re.compile(r"#[0-9a-fA-F]{6}\b|[\"']tab:")
    package = Path(vrpmkr.__file__).parent
    others = [p for p in package.rglob("*.py") if p.name != "style.py"]
    assert not [p.name for p in others if color.search(p.read_text("utf-8"))]


def test_freight_stops_look_like_what_happens_there() -> None:
    marks = [style.stop_mark(1.0, 0.0), style.stop_mark(0.0, 1.0)]
    assert (*marks, style.stop_mark(1.0, 1.0)) == FREIGHT
    both = style.PICKUP_AND_DELIVERY
    assert {both.color, both.second_color} == {m.color for m in marks}
