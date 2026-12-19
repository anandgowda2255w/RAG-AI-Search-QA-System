"""Show an answer with its sources.

Model and document text is always escaped. Otherwise a malicious document could make the
answer load a remote image and leak the conversation through its address.
"""

import re
from html import escape

import streamlit as st

from rag.agent.state import State


def highlight(text: str, quotes: list[str]) -> str:
    html = escape(text)
    for quote in quotes:
        pattern = r"\s+".join(re.escape(escape(word)) for word in quote.split())
        if pattern:
            html = re.sub(
                pattern,
                lambda m: f"<mark>{m[0]}</mark>",
                html,
                count=1,
                flags=re.IGNORECASE,
            )
    return html


def show_answer(store, state: State) -> None:
    if trace := state.get("trace"):
        with st.expander(
            f"{trace['model']} · {trace['ms']} ms · "
            + ("cache hit" if trace["cache"] else "live")
        ):
            st.json(trace)
    claims = state.get("claims")
    if not claims:
        st.text(state["answer"])
        return

    sources = list({c["source"].id: c["source"] for c in claims}.values())
    number = {s.id: i for i, s in enumerate(sources, 1)}
    body = " ".join(
        f"{escape(c['text'])}<sup>{number[c['source'].id]}</sup>" for c in claims
    )
    st.markdown(f'<div class="answer">{body}</div>', unsafe_allow_html=True)

    for source in sources:
        with st.expander(f"{number[source.id]}. {source.document}, page {source.page}"):
            if image := store.image(source.id):
                st.image(image)
            quotes = [c["quote"] for c in claims if c["source"].id == source.id]
            st.markdown(
                f'<div class="passage">{highlight(source.text, quotes)}</div>',
                unsafe_allow_html=True,
            )
