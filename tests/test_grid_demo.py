"""Unit tests for the Day-9 grid demo environment + tool handlers."""

from __future__ import annotations

from demos.grid import Grid, Player, default_grid, make_grid_tools


def _handler(player: Player, grid: Grid, name: str) -> object:
    """Helper: pull the handler callable for a named tool."""
    tools = make_grid_tools(grid, player)
    matches = [t.handler for t in tools if t.schema["name"] == name]
    assert matches, f"tool {name!r} not found"
    return matches[0]


def test_default_grid_shape() -> None:
    grid = default_grid()
    assert grid.width == 5
    assert grid.height == 5
    assert grid.start == (0, 4)
    assert grid.goal == (4, 0)
    assert (3, 0) in grid.walls
    assert (1, 1) in grid.walls
    assert (3, 3) in grid.walls
    assert (0, 0) not in grid.walls


def test_player_starts_and_resets() -> None:
    grid = default_grid()
    player = Player(position=grid.start)
    assert player.position == grid.start
    player.position = (2, 2)
    player.reset(grid.start)
    assert player.position == grid.start


def test_move_north_from_start_succeeds() -> None:
    grid = default_grid()
    player = Player(position=grid.start)
    move = _handler(player, grid, "move")
    result = move({"direction": "north"})  # type: ignore[operator]
    assert player.position == (0, 3)
    assert "moved to (0, 3)" in result


def test_move_into_wall_blocked() -> None:
    grid = default_grid()
    player = Player(position=(0, 1))
    move = _handler(player, grid, "move")
    result = move({"direction": "east"})  # type: ignore[operator]
    assert player.position == (0, 1)
    assert result.startswith("blocked")
    assert "(1, 1)" in result


def test_move_out_of_bounds_blocked() -> None:
    grid = default_grid()
    player = Player(position=grid.start)
    move = _handler(player, grid, "move")
    result = move({"direction": "south"})  # type: ignore[operator]
    assert player.position == grid.start
    assert result.startswith("blocked")
    assert "out of bounds" in result


def test_look_around_describes_neighbors() -> None:
    grid = default_grid()
    player = Player(position=grid.start)
    look = _handler(player, grid, "look_around")
    result = look({})  # type: ignore[operator]
    for direction in ("north", "south", "east", "west"):
        assert result.count(f"{direction}:") == 1, f"{direction} not described once"
    assert "south: out_of_bounds" in result
    assert "west: out_of_bounds" in result
    assert "current: (0, 4)" in result
    assert "goal: (4, 0)" in result


def test_reaching_goal_yields_marker() -> None:
    grid = default_grid()
    player = Player(position=(3, 0))
    move = _handler(player, grid, "move")
    result = move({"direction": "east"})  # type: ignore[operator]
    assert player.position == (4, 0)
    assert "GOAL REACHED" in result


def test_move_unknown_direction_returns_error() -> None:
    grid = default_grid()
    player = Player(position=grid.start)
    move = _handler(player, grid, "move")
    result = move({"direction": "diagonal"})  # type: ignore[operator]
    assert player.position == grid.start
    assert result.startswith("error")
