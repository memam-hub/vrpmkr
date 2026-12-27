"""
Recipes: small files from which InstanceMaker recreates a generated instance or suite.

A recipe holds everything that the result depends on: the seed, all arguments and maker
settings, and the versions of the generators. A checksum of each scenario proves that the
recreated instance is the same one.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

from . import __version__

if TYPE_CHECKING:
    from .scenario import ProblemScenario

RECIPE_SCHEMA = 1

# Every version of each generator, with the vrpmkr release that contains it. Add a
# version whenever the same recipe gives another result, including changes to the
# built-in algorithm, as it sets the fleet size. Only the latest version can be run.
GENERATOR_RELEASES: dict[str, dict[int, str]] = {
    "scenario": {
        1: "unreleased",
        2: "unreleased",
        3: "unreleased",
        4: "unreleased",
        5: "unreleased",
        6: "unreleased",
        7: "unreleased",
        8: "unreleased",
        9: "unreleased",
        10: "unreleased",
        11: "unreleased",
        12: "unreleased",
    },
    "map": {
        1: "unreleased",
        2: "unreleased",
        3: "unreleased",
        4: "unreleased",
        5: "unreleased",
        6: "unreleased",
        7: "unreleased",
        8: "unreleased",
        9: "unreleased",
        10: "unreleased",
        11: "unreleased",
    },
}


class RecipeError(ValueError):
    """Raised when a recipe is missing, unreadable, or does not give the same result."""


def generator_versions(has_generated_map: bool = False) -> dict[str, int]:
    """
    Return the current version of each generator that an instance depends on.

    Args:
        has_generated_map: Whether its street map was generated, see TownStyle.make_map.
    """
    versions = {name: max(releases) for name, releases in GENERATOR_RELEASES.items()}
    if not has_generated_map:
        del versions["map"]
    return versions


def _canonical(value: Any) -> Any:
    """
    Write equal values equally: all numbers as floats with 9 significant digits, so that
    neither their type nor the last bits of a calculation matter, and tuples as lists.
    Entries with the value None are left out, so that a new optional setting does not
    change the checksums of scenarios that do not use it.
    """
    if isinstance(value, Mapping):
        return {
            str(key): _canonical(item)
            for key, item in value.items()
            if item is not None
        }
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, Real) and not isinstance(value, bool):
        return float(f"{float(value):.9g}")
    return value


def checksum_of(data: Mapping[str, Any]) -> str:
    """Return the SHA-256 checksum of serialized data."""
    text = json.dumps(_canonical(data), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def scenario_checksum(scenario: ProblemScenario) -> str:
    """
    Return the checksum of a scenario, without its generation data. A street map counts
    with its own checksum, which is computed only once if scenarios share the map.
    """
    streets = scenario.network.streets
    data = scenario.to_dict(include_streets=False)
    del data["generation_data"]
    return checksum_of(data | {"streets": streets.checksum if streets else None})


@dataclass(frozen=True, kw_only=True)
class _Recipe:
    """
    What the recipes of instances and suites have in common.

    Attributes:
        inputs: Arguments of the generating method and settings of the maker.
        generators: Version of each generator that was used.
        vrpmkr_version: Version of vrpmkr that was used, for information.
        schema: Version of the recipe format.
    """

    inputs: dict[str, Any]
    generators: dict[str, int]
    vrpmkr_version: str = __version__
    schema: int = RECIPE_SCHEMA

    def check_versions(self) -> None:
        """
        Check that the installed vrpmkr has the generators that were used.

        Raises:
            RecipeError: If it does not, with the release to use instead.
        """
        current = generator_versions(has_generated_map=True)
        if unknown := self.generators.keys() - current.keys():
            raise RecipeError(
                f"the recipe uses the generators {sorted(unknown)}, which this vrpmkr "
                "does not have"
            )
        for name, version in self.generators.items():
            if version == current[name]:
                continue
            release = GENERATOR_RELEASES[name].get(version, "unknown to this version")
            raise RecipeError(
                f"the recipe needs version {version} of the {name} generator (vrpmkr "
                f"release: {release}), but this vrpmkr has version {current[name]}. "
                f"The recipe was made with vrpmkr {self.vrpmkr_version}."
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """
        Create a recipe from the output of to_dict().

        Raises:
            RecipeError: If the data is not a recipe, or has another schema version.
        """
        if not isinstance(data, dict) or "schema" not in data:
            raise RecipeError("not a recipe: it has no schema version")
        if data["schema"] != RECIPE_SCHEMA:
            raise RecipeError(
                f"the recipe has schema version {data['schema']}, but this vrpmkr "
                f"reads version {RECIPE_SCHEMA}"
            )
        try:
            return cls(**data)
        except TypeError as excp:
            raise RecipeError(f"not a valid recipe: {excp}") from excp

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return asdict(self)

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Load a recipe from a JSON file."""
        with open(path, "r", encoding="utf-8") as file:
            return cls.from_dict(json.load(file))

    def save(self, path: str | Path) -> str:
        """Save the recipe to a JSON file and return the file path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(self.to_dict(), file, indent=2)
        return str(path)


@dataclass(frozen=True, kw_only=True)
class InstanceRecipe(_Recipe):
    """
    Everything needed to recreate a generated instance, see InstanceMaker.from_recipe.
    It covers the scenario and the built-in solution, not the solutions of other
    algorithms.

    Attributes:
        checksum: Checksum of the scenario, see scenario_checksum.
    """

    checksum: str


@dataclass(frozen=True, kw_only=True)
class SuiteRecipe(_Recipe):
    """
    Everything needed to recreate all files of a suite, see
    InstanceMaker.suite_from_recipe.

    Attributes:
        checksums: Checksum of each scenario, by name.
    """

    checksums: dict[str, str]
