"""Unit tests: blocks between the streets, and their land use."""

import json
import math

import matplotlib.pyplot as plt
import numpy as np
import pytest

from vrpmkr import Block, LandUse, RoadClass, Street, StreetMap, TownStyle
from vrpmkr.streets import find_blocks
from vrpmkr.towns import _Town

pytestmark = pytest.mark.unit

HOMES, SHOPS, PARK = LandUse.RESIDENTIAL, LandUse.COMMERCIAL, LandUse.OPEN_SPACE

# 3 ------- 2    Two blocks, separated by the street from 4 to 5: homes on the left, and
# |    5    |    shops on the right. A dead end leads from 0 into the homes.
# | 6  |    |
# |/   |    |
# 0 -- 4 -- 1
CORNERS = [(0, 0), (400, 0), (400, 300), (0, 300), (200, 0), (200, 300), (50, 50)]


@pytest.fixture
def two_blocks() -> StreetMap:
    return StreetMap(
        [(float(x), float(y)) for x, y in CORNERS],
        [
            Street(0, 4, 30.0, left=HOMES),
            Street(4, 1, 30.0, left=SHOPS),
            Street(1, 2, 30.0, left=SHOPS),
            Street(2, 5, 30.0, left=SHOPS),
            Street(5, 3, 30.0, left=HOMES),
            Street(3, 0, 30.0, left=HOMES),
            Street(4, 5, 30.0, left=HOMES, right=SHOPS),
            Street(0, 6, 30.0, left=HOMES, right=HOMES),
        ],
    )


def _area(block: Block) -> float:
    x, y = np.array(block.outline).T
    return float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum() / 2)


class TestBlocks:
    def test_blocks_and_their_land_use(self, two_blocks) -> None:
        found = {b.land_use: _area(b) for b in two_blocks.blocks()}
        assert found == pytest.approx({HOMES: 60_000.0, SHOPS: 60_000.0})

    def test_dead_end_belongs_to_the_block_on_both_sides(self, two_blocks) -> None:
        homes = next(b for b in two_blocks.blocks() if b.land_use == HOMES)
        assert {(7, True), (7, False)} <= set(homes.sides)

    def test_highway_does_not_split_a_block(self, two_blocks) -> None:
        highway = Street(0, 2, 130.0, RoadClass.HIGHWAY)
        streets = [*two_blocks.streets, highway]
        assert len(find_blocks(two_blocks.crossings, streets, two_blocks.area)) == 2

    def test_edge_of_the_map_closes_open_blocks(self) -> None:
        # a cross whose four roads lead beyond the map
        crossings = [(500.0, 500.0), (0.0, 500.0), (1e3, 500.0), (500.0, 0.0)]
        crossings.append((500.0, 1e3))
        streets = [Street(0, i, 50.0) for i in range(1, 5)]
        blocks = find_blocks(crossings, streets, (0.0, 0.0, 1e3, 1e3))
        assert [_area(b) for b in blocks] == pytest.approx([250_000.0] * 4)

    # no road of these small towns reaches the upper or lower edge of the map
    @pytest.mark.parametrize(
        "style, seed", [("old_town", 11), ("small_town", 8), ("small_town", 11)]
    )
    def test_blocks_of_a_town_cover_the_whole_map(self, style, seed) -> None:
        town = getattr(TownStyle, style)().make_map(seed)
        assert town.side_m == getattr(TownStyle, style)().side_m
        blocks = town.blocks()
        assert min(map(_area, blocks)) > 0.0
        assert sum(map(_area, blocks)) == pytest.approx(town.side_m**2, rel=0.001)


class TestLandUse:
    def test_weight_is_the_mean_of_both_sides(self, two_blocks) -> None:
        weights = two_blocks.land_use_weights({SHOPS: 4.0, HOMES: 1.0})
        assert list(weights) == [0.5, 2.0, 2.0, 2.0, 0.5, 0.5, 2.5, 1.0]
        assert not two_blocks.land_use_weights({PARK: 1.0}).any()

    def test_map_without_land_uses_has_equal_weights(self, town) -> None:
        assert not town.has_land_uses
        assert set(town.land_use_weights({SHOPS: 4.0})) == {1.0}

    def test_land_use_survives_a_round_trip(self, two_blocks) -> None:
        data = json.loads(json.dumps(two_blocks.to_dict()))
        assert StreetMap.from_dict(data) == two_blocks

    def test_highway_accesses_are_on_the_other_roads(self) -> None:
        town = StreetMap(
            [(0.0, 0.0), (1e3, 0.0), (1e3, 1e3)],
            [
                Street(0, 1, 100.0, RoadClass.COUNTRY_ROAD),
                Street(1, 2, 130.0, RoadClass.HIGHWAY),
            ],
        )
        assert town.highway_accesses(100.0) == [pytest.approx((900.0, 0.0))]


@pytest.fixture(scope="module", params=["grid_city", "old_town", "small_town"])
def example(request) -> StreetMap:
    return getattr(TownStyle, request.param)().make_map(seed=11)


@pytest.mark.parametrize("seed", [8, 10, 11])
def test_industry_is_not_in_the_center_of_a_small_town(seed) -> None:
    style = TownStyle.small_town()
    center = _Town(style, seed).center
    town = style.make_map(seed)
    away = [
        math.dist(town.middles[i], center)
        for i, s in enumerate(town.streets)
        if LandUse.INDUSTRIAL in (s.left, s.right)
    ]
    assert away and min(away) > 250.0


class TestTowns:
    def test_both_sides_of_all_streets_have_a_land_use(self, example) -> None:
        for s in example.streets:
            is_known = s.left is not None and s.right is not None
            assert is_known == s.road.allows_stops

    def test_industry_is_at_a_main_road_and_not_in_the_center(self, example) -> None:
        industry = [
            i
            for i, s in enumerate(example.streets)
            if LandUse.INDUSTRIAL in (s.left, s.right)
        ]
        assert any(example.streets[i].road == RoadClass.ARTERIAL for i in industry)
        middle = np.array(example.crossings).mean(0)
        away = np.hypot(*(example.middles[industry] - middle).T)
        assert away.min() > 300.0

    def test_center_has_more_shops_than_the_outskirts(self, example) -> None:
        shops = example.land_use_weights(
            {SHOPS: 1.0, LandUse.MIXED: 1.0, LandUse.FARMLAND: 0.0}
        )
        order = np.argsort(
            -example.demand / example.lengths
        )  # from the center outwards
        tenth = len(order) // 10
        assert shops[order[:tenth]].mean() > 1.5 * shops[order[tenth:]].mean()


def test_plots_leave_the_font_settings_alone(two_blocks, tmp_path) -> None:
    from vrpmkr.network import plot_style

    before = plt.rcParams["font.size"], plt.rcParams["font.family"]
    with plot_style():
        assert plt.rcParams["font.size"] == 24
        _, ax = plt.subplots()
        two_blocks.plot(ax)
        plt.savefig(tmp_path / "a.png")
        plt.close()
    assert (plt.rcParams["font.size"], plt.rcParams["font.family"]) == before
