import streamlit as st

from rag import agent
from rag.agent.state import State
from rag.models.client import LLMError

from .answer import show_answer


def describe(step: str, state: State) -> str | None:
    """One line about what the agent just did."""
    match step:
        case "plan" if state.get("queries"):
            return "Planned searches: " + " · ".join(state["queries"])
        case "retrieve":
            hidden = f", hid {state['hidden']} suspicious" if state["hidden"] else ""
            return f"Searched and reranked, kept {len(state['sources'])} passages{hidden}"
        case "answer":
            return f"Drafted {len(state['draft'])} claims"
        case "verify":
            return f"Verified {len(state['claims'])} of {len(state['draft'])} claims against the sources"
        case "search_again":
            return f"Something is missing, searching again: {state['queries'][0]}"
    return None


def ask(store, question: str, history: list[tuple[str, str]]) -> State | None:
    with st.status("Working on it…") as status:
        state = None
        try:
            for step, state in agent.run(store, question, history):
                if line := describe(step, state):
                    status.write(line)
        except LLMError as e:
            status.update(label="No model available", state="error", expanded=True)
            st.error(f"{e} Add a free API key to .env, or start Ollama.")
            return None
        provider = state.get("provider")
        status.update(label=f"Answered by {provider}" if state.get("claims") else "Done", state="complete")
    return state


def render(store) -> None:
    st.title("Ask your documents")
    st.caption("Every statement is checked against a quote from your files. If no answer passes the checks, you'll be told.")

    turns = st.session_state.setdefault("turns", [])
    for question, state in turns:
        st.chat_message("user").text(question)
        with st.chat_message("assistant"):
            show_answer(store, state)

    if question := st.chat_input("Ask a question in English or Japanese"):
        st.chat_message("user").text(question)
        with st.chat_message("assistant"):
            state = ask(store, question, [(q, s["answer"]) for q, s in turns])
            if state:
                show_answer(store, state)
                turns.append((question, state))
