"""How the steps connect: plan -> retrieve -> answer -> verify, searching again when something is missing."""

from functools import partial

from langgraph.graph import END, START, StateGraph

from . import nodes
from .state import State

MAX_ROUNDS = 2


def after_plan(state: State) -> str:
    return END if state.get("answer") else "retrieve_step"


def after_verify(state: State) -> str:
    more = state["missing"].strip() and state["rounds"] < MAX_ROUNDS
    return "search_again_step" if more else "finish_step"


def build(store):
    steps = {
        "plan": nodes.plan,
        "retrieve": partial(nodes.retrieve, store),
        "answer": nodes.answer,
        "verify": nodes.verify,
        "search_again": nodes.search_again,
        "finish": nodes.finish,
    }
    graph = StateGraph(State)
    for name, step in steps.items():
        graph.add_node(f"{name}_step", step)  # node names can't match state keys
    graph.add_edge(START, "plan_step")
    graph.add_conditional_edges("plan_step", after_plan)
    graph.add_edge("retrieve_step", "answer_step")
    graph.add_edge("answer_step", "verify_step")
    graph.add_conditional_edges("verify_step", after_verify)
    graph.add_edge("search_again_step", "retrieve_step")
    graph.add_edge("finish_step", END)
    return graph.compile()


def run(store, question: str, history: list[tuple[str, str]] = ()):
    """Yield (step name, full state so far) as the agent works."""
    state: State = {"question": question, "history": list(history)}
    for update in build(store).stream(state, stream_mode="updates"):
        for step, changes in update.items():
            state = {**state, **(changes or {})}
            yield step.removesuffix("_step"), state
