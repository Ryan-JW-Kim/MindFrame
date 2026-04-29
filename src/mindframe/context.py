"""Agent's prompt composition: callable that turns MindState into the prompt string.

Day-3 design: Agent's prompt-building is just a function from ``MindState``
to ``str``. The library ships ``state_regeneration_renderer`` as the
default — it wraps ``goal`` and ``mindstate`` in tagged sections and ends
with a "pick your next action" cue. Downstream variants (e.g., the Day-5
baseline ReAct mode that closes over a running trajectory) provide their
own callable matching the ``RenderContext`` type.

The renderer is intentionally NOT a class: a free function is the
narrowest interface that does the job, and it composes cleanly with
closures for stateful variants.
"""

from __future__ import annotations

from collections.abc import Callable

from mindframe.state import MindState

RenderContext = Callable[[MindState], str]
"""Type alias for any callable that builds the Agent's prompt string from a MindState."""


def state_regeneration_renderer(state: MindState) -> str:
    """Default Agent renderer: pin the goal, include the mindstate, cue the next action.

    The output has three regions joined by blank lines:
    1. ``<goal>...</goal>`` — the immutable run goal.
    2. ``<mindstate>\\n...\\n</mindstate>`` — Cortex's latest synthesis.
    3. ``Pick your next action now.`` — terminal cue biasing toward a tool call.

    Tagged sections let downstream consumers scrape the rendered prompt
    deterministically; the cue ensures the LLM doesn't drift into open
    chat when no obvious tool jumps out.
    """
    return (
        f"<goal>{state.goal}</goal>\n\n"
        f"<mindstate>\n{state.mindstate}\n</mindstate>\n\n"
        f"Pick your next action now."
    )
