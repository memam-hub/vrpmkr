"""
Keep the generated parts of ARCHITECTURE.md in step with the code.

Rewrites every block between "<!-- generated:NAME -->" and "<!-- /generated -->",
and checks that every test linked as "path/to/test_file.py::test_name" exists.

    python scripts/update_architecture.py          # rewrite the generated blocks
    python scripts/update_architecture.py --check  # exit 1 if stale (used in CI)
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

from vrpmkr import InstanceMaker
from vrpmkr.core import FreightAgent, PassengerAgent
from vrpmkr.spec import PROBLEM_CONTEXT_CONFIG

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "ARCHITECTURE.md"
PACKAGE = ROOT / "src" / "vrpmkr"
BLOCK = re.compile(
    r"(<!-- generated:(?P<name>[\w-]+) -->\n).*?(<!-- /generated -->)", re.DOTALL
)
TEST_LINK = re.compile(r"(tests/[\w/]+\.py)::(\w+)")


def _modules() -> dict[str, ast.Module]:
    """Return the parsed modules by dotted name, without __init__ files."""
    return {
        ".".join(path.relative_to(PACKAGE).with_suffix("").parts): ast.parse(
            path.read_text(encoding="utf-8")
        )
        for path in sorted(PACKAGE.rglob("*.py"))
        if path.stem != "__init__"
    }


def _table(header: Iterable[str], rows: Iterable[Iterable[str]]) -> str:
    """Format a Markdown table."""
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("|" + "---|" * len(lines[0].strip("| ").split(" | ")))
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _first_sentence(module: ast.Module) -> str:
    """Return the first sentence of a module docstring, on one line."""
    text = " ".join((ast.get_docstring(module) or "").split())
    return re.split(r"(?<=\.)\s", text, maxsplit=1)[0]


def modules_block() -> str:
    """List each module with its purpose and public classes."""
    rows = []
    for name, module in _modules().items():
        classes = [
            f"`{node.name}`"
            for node in module.body
            if isinstance(node, ast.ClassDef) and not node.name.startswith("_")
        ]
        rows.append(
            (
                f"`{name.replace('.', '/')}.py`",
                _first_sentence(module),
                ", ".join(classes),
            )
        )
    return _table(("Module", "Purpose", "Public classes"), rows)


def _unit(name: str) -> str:
    """Return the node of a module in the import diagram: itself or its package."""
    return name.split(".")[0]


def _imported_unit(name: str, nodes: Iterable[ast.AST], names: set[str]) -> set[str]:
    """Return which other modules or packages the given nodes of a module import."""
    found: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.ImportFrom) and node.level > 0:
            parents = name.split(".")[: -node.level]
            targets = [node.module] if node.module else [a.name for a in node.names]
            found.update(_unit(".".join([*parents, t])) for t in targets)
    return (found & {_unit(n) for n in names}) - {_unit(name)}


def dependencies_block() -> str:
    """Draw the imports between modules; dotted arrows are typing-only or lazy."""
    modules = _modules()
    names = set(modules)
    direct: set[tuple[str, str]] = set()
    every: set[tuple[str, str]] = set()
    for name, module in modules.items():
        unit = _unit(name)
        direct |= {(unit, t) for t in _imported_unit(name, module.body, names)}
        every |= {(unit, t) for t in _imported_unit(name, ast.walk(module), names)}
    lines = [
        f"  {a} {'-->' if (a, b) in direct else '-.->'} {b}" for a, b in sorted(every)
    ]
    return "\n".join(["```mermaid", "flowchart LR", *lines, "```"])


def contexts_block() -> str:
    """List the fixed policy of each problem context."""
    rows = [
        (
            f"`{context}`",
            f"`{cfg.request_cls.__name__}`",
            f"`{cfg.agent_cls.__name__}`",
            cfg.start_load,
            cfg.end_load,
            cfg.stop_policy,
        )
        for context, cfg in PROBLEM_CONTEXT_CONFIG.items()
    ]
    header = ("Context", "Request", "Agent", "Start load", "End load", "Stop policy")
    return _table(header, rows)


def sizes_block() -> str:
    """List the default sampling ranges of each request kind and size."""
    keys = ("requests", "stations", "duplicates", "max_agents")
    rows = [
        (
            str(kind),
            str(size),
            *(str(lo) if lo == hi else f"{lo}-{hi}" for lo, hi in (r[k] for k in keys)),
        )
        for kind, by_size in InstanceMaker(seed=0).size_ranges.items()
        for size, r in by_size.items()
    ]
    return _table(("Kind", "Size", *keys), rows)


def agents_block() -> str:
    """List the main defaults of the built-in agents."""
    rows = []
    for cls in (PassengerAgent, FreightAgent):
        agent = cls(location=(0.0, 0.0), node_idx=0)
        rows.append(
            (
                f"`{cls.__name__}`",
                f"{agent.max_load:g} {agent.LOAD_UNIT_LABEL}",
                f"{agent.battery_capacity_kWh:g} kWh",
                f"{agent.soc_min:g}",
                f"{agent.max_shift_h:g} h",
            )
        )
    header = ("Agent", "Max load", "Battery", "Minimum SoC", "Longest shift")
    return _table(header, rows)


BLOCKS: dict[str, Callable[[], str]] = {
    "modules": modules_block,
    "dependencies": dependencies_block,
    "contexts": contexts_block,
    "sizes": sizes_block,
    "agents": agents_block,
}


def render(text: str) -> str:
    """Return the document with every generated block rebuilt."""
    missing = set(BLOCKS) - {m["name"] for m in BLOCK.finditer(text)}
    if missing:
        raise ValueError(f"{DOC.name} has no block for: {sorted(missing)}")
    return BLOCK.sub(lambda m: f"{m[1]}{BLOCKS[m['name']]()}\n{m[3]}", text)


def broken_test_links(text: str) -> list[str]:
    """Return the linked tests that do not exist."""
    broken = []
    for path, test in TEST_LINK.findall(text):
        file = ROOT / path
        if not file.is_file() or not re.search(
            rf"def {test}\(", file.read_text(encoding="utf-8")
        ):
            broken.append(f"{path}::{test}")
    return broken


def main() -> int:
    """Rewrite or check the document; return the process exit code."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="fail if stale")
    check = parser.parse_args().check

    current = DOC.read_text(encoding="utf-8")
    updated = render(current)
    broken = broken_test_links(updated)
    for link in broken:
        print(f"{DOC.name} links to a missing test: {link}", file=sys.stderr)
    if updated != current:
        if check:
            print(
                f"{DOC.name} is stale. Run: python scripts/update_architecture.py",
                file=sys.stderr,
            )
            return 1
        DOC.write_text(updated, encoding="utf-8")
        print(f"{DOC.name} updated")
    return 1 if broken else 0


if __name__ == "__main__":
    raise SystemExit(main())
