"""The colors and markers of all plots."""

import re
from pathlib import Path

import vrpmkr
from vrpmkr import LandUse, RoadClass, style

FREIGHT = (style.PICKUP, style.DELIVERY, style.PICKUP_AND_DELIVERY)
PLACES = (style.DEPOT, style.STATION, *FREIGHT)


def test_every_land_use_and_road_has_a_color() -> None:
    assert set(style.LAND_USE_COLORS) == {str(use) for use in LandUse}
    assert set(style.ROAD_LINES) == {str(road) for road in RoadClass}


def test_colors_stand_only_for_routes() -> None:
    assert len(set(style.ROUTE_COLORS)) == len(style.ROUTE_COLORS)
    for gray in (style.PLACE_COLOR, *(mark.window_color for mark in PLACES)):
        assert gray[1:3] == gray[3:5] == gray[5:7]


def test_every_kind_of_place_has_its_own_shape() -> None:
    assert len({mark.marker for mark in PLACES}) == len(PLACES)


def test_colors_are_only_set_in_the_style_module() -> None:
    color = re.compile(r"#[0-9a-fA-F]{6}\b|[\"']tab:")
    package = Path(vrpmkr.__file__).parent
    others = [p for p in package.rglob("*.py") if p.name != "style.py"]
    assert not [p.name for p in others if color.search(p.read_text("utf-8"))]


def test_freight_stops_look_like_what_happens_there() -> None:
    marks = [style.stop_mark(1.0, 0.0), style.stop_mark(0.0, 1.0)]
    assert (*marks, style.stop_mark(1.0, 1.0)) == FREIGHT
