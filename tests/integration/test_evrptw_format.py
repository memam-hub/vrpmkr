"""
Integration tests: import and export of E-VRPTW files (Schneider et al. 2014).

small_evrptw.txt is made up for these tests, in the layout of the original
files. Its battery lasts for 70 units of distance and takes 35 units of time to charge.
"""

import json
from pathlib import Path

import pytest

from vrpmkr import (
    InstanceMaker,
    LinearFreightAgent,
    NodeType,
    ProblemContext,
    ProblemInstance,
    ProblemScenario,
    ProblemSolution,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
    SolutionAlgorithm,
    SolutionFeasibilityError,
    load_evrptw,
    save_evrptw,
)

pytestmark = pytest.mark.integration

FILE = Path(__file__).with_name("small_evrptw.txt")


class Fixed(SolutionAlgorithm):
    name = "Fixed"

    def __init__(self, *routes: list[str]) -> None:
        self.routes = {f"agent_{i}": r for i, r in enumerate(routes, start=1)}

    def solve(self, scenario: ProblemScenario) -> ProblemSolution:
        return ProblemSolution.from_routes(scenario, self.routes)


def _generate(context: ProblemContext, **kwargs) -> ProblemInstance:
    return InstanceMaker(seed=1).generate_one(
        ScenarioSize.S,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=context,
        **kwargs,
    )


class TestLoad:
    def test_data_is_read_in_the_units_of_the_file(self) -> None:
        scenario = load_evrptw(FILE, nr_agents=2).scenario
        network = scenario.network
        assert scenario.spec.name == "small_evrptw"
        assert scenario.spec.context == ProblemContext.VRPL
        assert scenario.limits.has_hard_time_windows
        assert (len(scenario.agents), len(scenario.requests)) == (2, 3)
        # 1 unit of distance = 1 km = 1 unit of time (velocity 1) = 1/70 of the battery
        assert network.dist("a_1", "s_1") == pytest.approx(50_000.0)
        assert network.time("a_1", "s_1") == pytest.approx(50.0)
        drop = scenario.travel_soc_drop_agent("agent_1", "a_1", "s_1", 20.0)
        assert drop == pytest.approx(50.0 / 70.0)
        station = scenario.stations["station_2"]
        assert station.replenish_time(0.0, 1.0) == pytest.approx(35.0)
        assert station.replenish_time(0.4, 1.0) == pytest.approx(21.0)
        request = scenario.freight_request("request_1")
        assert (request.load_delivery, request.service_time) == (20.0, 10.0)
        assert (request.tw_early, request.tw_late) == (60.0, 120.0)
        names = scenario.generation_data["source_names"]
        assert names["request_1"] == "C12"
        assert names["station_2"] == "S7"

    def test_objective_is_the_total_distance(self) -> None:
        instance = load_evrptw(FILE, nr_agents=3)
        solution = instance.solve_with(
            Fixed(["s_3"], ["f_1_2", "s_1", "f_2_2"], ["f_3_2", "s_2", "f_4_2"])
        )
        # C5: 40, C12 with S7 on the way: 100, C3 with S7 before and after: 120
        assert solution.solution_info.objective == pytest.approx(40 + 100 + 120)

    def test_two_stations_in_a_row_are_allowed(self) -> None:
        instance = load_evrptw(FILE, nr_agents=3)
        routes = ["s_3"], ["f_1_1", "f_1_2", "s_1", "f_2_2"], ["f_3_2", "s_2", "f_4_2"]
        instance.solve_with(Fixed(*routes))

    def test_depot_closes_at_the_horizon(self) -> None:
        instance = load_evrptw(FILE, nr_agents=3)
        instance.scenario.depots["depot_1"].closing_time = 100.0
        routes = ["s_3"], ["f_1_2", "s_1", "f_2_2"], ["f_3_2", "s_2", "f_4_2"]
        with pytest.raises(SolutionFeasibilityError, match="closes"):
            instance.solve_with(Fixed(*routes))

    def test_built_in_algorithm_finds_a_small_fleet(self) -> None:
        instance = load_evrptw(FILE)
        if instance.solution.agent_journeys:
            instance.solution.validate_solution_feasibility()
        assert 1 <= len(instance.scenario.agents) <= 3

    def test_number_of_station_copies(self) -> None:
        scenario = load_evrptw(FILE, nr_agents=1, station_copies=2).scenario
        assert len(scenario.network.station_copies("station_1")) == 2

    def test_json_round_trip(self, tmp_path) -> None:
        instance = load_evrptw(FILE, nr_agents=3)
        instance.solve_with(
            Fixed(["s_3"], ["f_1_2", "s_1", "f_2_2"], ["f_3_2", "s_2", "f_4_2"])
        )
        path = instance.to_json(tmp_path / "instance.json")
        loaded = ProblemInstance.from_json(path)
        assert isinstance(loaded.scenario.agents["agent_1"], LinearFreightAgent)
        assert json.dumps(loaded.to_dict()) == json.dumps(instance.to_dict())
        with pytest.raises(ValueError, match="imported"):
            InstanceMaker(seed=1).generate_from_json_seed(path)

    @pytest.mark.parametrize(
        ("old", "new", "message"),
        [
            ("D0         d", "D0         x", "unknown location types"),
            ("S0         f", "S0         d", "exactly one depot"),
            ("C12        c          50.0", "C12        c          5o.0", "line 5"),
            ("v average Velocity /1.0/", "", "missing parameters"),
            ("C12        c          50.0 ", "C12        c ", "line 5"),
        ],
    )
    def test_malformed_files_raise(self, tmp_path, old, new, message) -> None:
        text = FILE.read_text(encoding="utf-8")
        assert old in text
        path = tmp_path / "broken.txt"
        path.write_text(text.replace(old, new), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            load_evrptw(path)


class TestSave:
    def test_exact_round_trip(self, tmp_path) -> None:
        original = load_evrptw(FILE, nr_agents=2).scenario
        path = save_evrptw(original, tmp_path / "small_evrptw.txt")
        rows = [
            [line.split() for line in Path(p).read_text(encoding="utf-8").splitlines()]
            for p in (FILE, path)
        ]
        assert len(rows[0]) == len(rows[1])
        for expected, actual in zip(*rows, strict=True):
            for a, b in zip(expected, actual, strict=True):
                try:
                    assert float(b.strip("/")) == pytest.approx(float(a.strip("/")))
                except ValueError:
                    assert a == b

    @pytest.mark.parametrize("context", [ProblemContext.VRPL, ProblemContext.VRPB])
    def test_generated_scenario_is_saved_only_as_an_approximation(
        self, tmp_path, context
    ) -> None:
        scenario = _generate(context).scenario
        path = tmp_path / "generated.txt"
        with pytest.raises(ValueError, match="linear"):
            save_evrptw(scenario, path)
        assert not path.exists()

        loaded = load_evrptw(save_evrptw(scenario, path, approximate=True)).scenario
        assert len(loaded.requests) == len(scenario.requests)
        assert len(loaded.stations) == len(scenario.stations)
        for name in scenario.requests:
            old, new = scenario.freight_request(name), loaded.freight_request(name)
            assert new.load_delivery == old.peak_load
            assert new.location == pytest.approx(old.location)
            assert (new.tw_early, new.tw_late) == (old.tw_early, old.tw_late)
        # travel times and energy use agree on average
        requests = [n.name for n in loaded.network.nodes if n.type == NodeType.freight]
        pairs = [(a, b) for a in requests for b in requests if a != b]
        for value in (
            lambda s, a, b: s.network.time(a, b),
            lambda s, a, b: s.travel_soc_drop_agent("agent_1", a, b, 600.0),
        ):
            ratio = sum(value(loaded, *p) for p in pairs) / sum(
                value(scenario, *p) for p in pairs
            )
            low, high = (0.8, 1.7) if value(scenario, *pairs[0]) < 1 else (0.8, 1.25)
            assert low < ratio < high

    @pytest.mark.parametrize(
        "context", [ProblemContext.DARP, ProblemContext.VRPPD, ProblemContext.VRPMDP]
    )
    def test_mixed_contexts_cannot_be_saved(self, tmp_path, context) -> None:
        with pytest.raises(ValueError, match="mixes"):
            save_evrptw(_generate(context).scenario, tmp_path / "x.txt", True)

    def test_several_depots_cannot_be_saved(self, tmp_path) -> None:
        scenario = _generate(ProblemContext.VRPL, nr_depots=2).scenario
        with pytest.raises(ValueError, match="one depot"):
            save_evrptw(scenario, tmp_path / "x.txt", True)


_HEADER = "StringID Type x y demand ReadyTime DueDate ServiceTime\n"
_VEHICLE = """
Q Vehicle fuel tank capacity /70.0/
C Vehicle load capacity /100.0/
r fuel consumption rate /1.0/
g inverse refueling rate /0.5/
v average Velocity /1.0/
"""


class TestBuiltInAlgorithmChargesOnTheWay:
    """
    The battery lasts for 70, and the station nearest to the unused agent is the one at
    the depot, where charging does not help.
    """

    @staticmethod
    def _solve(tmp_path: Path, *locations: str) -> tuple[ProblemInstance, list[str]]:
        rows = ["D0 d 0 0 0 0 1000 0", "S0 f 0 0 0 0 1000 0", *locations]
        path = tmp_path / "far.txt"
        path.write_text(_HEADER + "\n".join(rows) + "\n" + _VEHICLE)
        instance = load_evrptw(path, nr_agents=1)
        instance.solution.validate_solution_feasibility()
        names = instance.scenario.generation_data["source_names"]
        journey = instance.solution.agent_journeys["agent_1"]
        visits = [
            names[instance.scenario.network.node(n.name).creator]
            for n in journey.nodes[1:-1]
        ]
        return instance, visits

    def test_other_station_than_the_nearest(self, tmp_path: Path) -> None:
        # S2 is nearer to the depot than S1, but lies in the wrong direction
        instance, visits = self._solve(
            tmp_path,
            "S1 f 30 0 0 0 1000 0",
            "S2 f 0 -20 0 0 1000 0",
            "C1 c 45 0 10 0 1000 10",
        )
        assert visits == ["S1", "C1"]
        assert instance.solution.solution_info.objective == pytest.approx(90.0)

    def test_same_station_before_and_after(self, tmp_path: Path) -> None:
        instance, visits = self._solve(
            tmp_path, "S1 f 50 0 0 0 1000 0", "C1 c 80 0 10 0 1000 10"
        )
        assert visits == ["S1", "C1", "S1"]
        assert instance.solution.solution_info.objective == pytest.approx(160.0)

    def test_station_only_after(self, tmp_path: Path) -> None:
        # the direct trip takes 55; charging first would miss the window
        _, visits = self._solve(
            tmp_path, "S1 f 55 10 0 0 1000 0", "C1 c 55 0 10 0 60 10"
        )
        assert visits == ["C1", "S1"]

    def test_station_after_does_not_hide_a_late_request(self, tmp_path: Path) -> None:
        # as before, but the window closes before the agent can arrive
        with pytest.raises(SolutionFeasibilityError, match="does not serve every"):
            self._solve(tmp_path, "S1 f 55 10 0 0 1000 0", "C1 c 55 0 10 0 50 10")
