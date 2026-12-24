"""LangGraph, or a small stand-in where it can't be installed.

One of LangGraph's dependencies has no browser build, so the browser demo uses SmallGraph.
The pipeline is defined once, in service.py, and the tests run it on both.
"""

from collections.abc import Callable, Mapping
from typing import Any

State = dict[str, Any]


class SmallGraph:
    """Follows the same edges LangGraph would, one node at a time."""

    def __init__(self, _state: type) -> None:
        self._nodes: dict[str, Callable[[Any], Mapping[str, Any]]] = {}
        self._next: dict[str, Callable[[Any], str]] = {}

    def add_node(self, name: str, action: Callable[[Any], Mapping[str, Any]]) -> None:
        self._nodes[name] = action

    def add_edge(self, source: str, target: str) -> None:
        self._next[source] = lambda _state: target

    def add_conditional_edges(self, source: str, choose: Callable[[Any], str]) -> None:
        self._next[source] = choose

    def compile(self) -> "SmallGraph":
        return self

    def invoke(self, state: State) -> State:
        state = dict(state)
        name = self._next[START](state)
        while name != END:
            state |= self._nodes[name](state)
            name = self._next[name](state)
        return state


try:
    from langgraph.graph import END, START, StateGraph
except ImportError:
    START, END, StateGraph = "__start__", "__end__", SmallGraph  # type: ignore[misc, assignment]

__all__ = ["END", "START", "SmallGraph", "StateGraph"]
