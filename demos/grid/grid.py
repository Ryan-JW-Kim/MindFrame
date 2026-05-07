"""5x5 grid environment + ``look_around`` / ``move`` tools for the demo.

``Grid`` is immutable level data. ``Player`` is a mutable position
holder. ``make_grid_tools(grid, player)`` returns the two ``AppTool``
instances the Agent uses; both close over the supplied grid + player.

Coordinate convention: ``(x, y)`` with ``x`` increasing east (right),
``y`` increasing south (down). Origin ``(0, 0)`` is the top-left.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mindframe import AppTool

_DIRECTIONS: dict[str, tuple[int, int]] = {
    "north": (0, -1),
    "south": (0, 1),
    "east": (1, 0),
    "west": (-1, 0),
}


@dataclass(frozen=True)
class Grid:
    """Immutable grid level: dimensions, walls, start, goal."""

    width: int
    height: int
    walls: frozenset[tuple[int, int]]
    start: tuple[int, int]
    goal: tuple[int, int]

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def is_wall(self, x: int, y: int) -> bool:
        return (x, y) in self.walls

    def is_goal(self, x: int, y: int) -> bool:
        return (x, y) == self.goal

    def render(
        self,
        player: Player,
        visited: set[tuple[int, int]] | None = None,
    ) -> str:
        """Multi-line ASCII render. ``@`` = player, ``S`` = start, ``G`` = goal,
        ``#`` = wall, ``*`` = visited (not start/goal/current), ``.`` = open."""
        visited = visited or set()
        rows: list[str] = []
        for y in range(self.height):
            cells: list[str] = []
            for x in range(self.width):
                if (x, y) == player.position:
                    cells.append("@")
                elif (x, y) == self.goal:
                    cells.append("G")
                elif (x, y) == self.start:
                    cells.append("S")
                elif (x, y) in self.walls:
                    cells.append("#")
                elif (x, y) in visited:
                    cells.append("*")
                else:
                    cells.append(".")
            rows.append(" ".join(cells))
        return "\n".join(rows)


@dataclass
class Player:
    """Mutable player position."""

    position: tuple[int, int]

    def reset(self, start: tuple[int, int]) -> None:
        self.position = start


def default_grid() -> Grid:
    """Canonical 5x5 fixture used by the demo + tests.

    Layout (S=start, G=goal, #=wall, .=open)::

        . . . # G
        . # . # .
        . # . . .
        . # # # .
        S . . . .
    """
    walls = frozenset(
        {
            (3, 0),
            (1, 1), (3, 1),
            (1, 2),
            (1, 3), (2, 3), (3, 3),
        }
    )
    return Grid(
        width=5,
        height=5,
        walls=walls,
        start=(0, 4),
        goal=(4, 0),
    )


def _describe_cell(grid: Grid, x: int, y: int) -> str:
    if not grid.in_bounds(x, y):
        return "out_of_bounds"
    if grid.is_wall(x, y):
        return "wall"
    if grid.is_goal(x, y):
        return "goal"
    return "open"


def _look_around_handler(grid: Grid, player: Player) -> Any:
    def handler(args: dict[str, Any]) -> str:
        del args  # no input
        x, y = player.position
        lines = [
            f"current: ({x}, {y})",
            f"goal: ({grid.goal[0]}, {grid.goal[1]})",
        ]
        for direction, (dx, dy) in _DIRECTIONS.items():
            lines.append(f"{direction}: {_describe_cell(grid, x + dx, y + dy)}")
        return "\n".join(lines)

    return handler


def _move_handler(grid: Grid, player: Player) -> Any:
    def handler(args: dict[str, Any]) -> str:
        direction = args.get("direction")
        if direction not in _DIRECTIONS:
            return f"error: unknown direction {direction!r}"
        dx, dy = _DIRECTIONS[direction]
        x, y = player.position
        tx, ty = x + dx, y + dy
        if not grid.in_bounds(tx, ty):
            return "blocked: out of bounds"
        if grid.is_wall(tx, ty):
            return f"blocked: wall at ({tx}, {ty})"
        player.position = (tx, ty)
        if grid.is_goal(tx, ty):
            return f"moved to ({tx}, {ty}) — GOAL REACHED"
        return f"moved to ({tx}, {ty})"

    return handler


_LOOK_AROUND_SCHEMA: dict[str, Any] = {
    "name": "look_around",
    "description": "Describe the current cell and its four cardinal neighbors.",
    "input_schema": {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    },
}

_MOVE_SCHEMA: dict[str, Any] = {
    "name": "move",
    "description": "Move one cell in the given cardinal direction.",
    "input_schema": {
        "type": "object",
        "properties": {
            "direction": {
                "type": "string",
                "enum": ["north", "south", "east", "west"],
                "description": "Cardinal direction to move.",
            },
        },
        "required": ["direction"],
        "additionalProperties": False,
    },
}


def make_grid_tools(grid: Grid, player: Player) -> list[AppTool]:
    """Wrap ``look_around`` and ``move`` as ``AppTool`` instances."""
    return [
        AppTool(schema=_LOOK_AROUND_SCHEMA, handler=_look_around_handler(grid, player)),
        AppTool(schema=_MOVE_SCHEMA, handler=_move_handler(grid, player)),
    ]
