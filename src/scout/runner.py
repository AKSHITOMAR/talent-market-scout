"""Drive the graph, handling every interrupt() with a callback. Used by CLI, samples, tests."""
import uuid
from typing import Callable

from langgraph.types import Command

from .graph import build_graph


def run(inputs: dict, ask: Callable[[dict], object], graph=None, thread_id: str | None = None) -> dict:
    graph = graph or build_graph()
    cfg = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}   # same thread => resume
    result = graph.invoke(inputs, cfg)
    while result.get("__interrupt__"):
        payload = result["__interrupt__"][0].value
        result = graph.invoke(Command(resume=ask(payload)), cfg)
    return result
