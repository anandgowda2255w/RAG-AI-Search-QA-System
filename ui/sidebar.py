import logging
from pathlib import Path

import streamlit as st

from rag.ingestion.loader import FILE_TYPES, add_file
from rag.models.providers import providers

SAMPLES = Path(__file__).parent.parent / "samples"


def add(store, files: list[tuple[str, bytes]], replace: bool = False) -> None:
    for name, data in files:
        with st.spinner(f"Reading {name}…"):
            try:
                count, warnings = add_file(store, name, data, replace)
            except ValueError as e:
                count, warnings = 0, [str(e)]
            except Exception:  # a broken file shouldn't stop the others
                logging.getLogger(__name__).exception("upload failed")
                count, warnings = 0, [f"{name}: this file couldn't be added"]
        if count:
            st.toast(f"Added {name}", icon="✅")
        for warning in warnings:
            st.warning(warning)


def render(store) -> None:
    with st.sidebar:
        st.header("Documents")
        with st.form("upload", clear_on_submit=True, border=False):
            files = st.file_uploader("PDFs, text or images", type=FILE_TYPES, accept_multiple_files=True)
            replace = st.checkbox("Replace documents with the same name")
            if st.form_submit_button("Add to library", type="primary", width="stretch") and files:
                add(store, [(f.name, f.getvalue()) for f in files], replace)

        documents = store.documents()
        samples = st.empty()
        if not documents and samples.button("Try the sample documents", width="stretch"):
            samples.empty()
            add(store, [(p.name, p.read_bytes()) for p in sorted(SAMPLES.iterdir())])
            documents = store.documents()
        for name, count in documents:
            label, button = st.columns([5, 1], vertical_alignment="center")
            label.markdown(f"**{name}**  \n:gray[{count} passage{'s' if count > 1 else ''}]")
            if button.button("✕", key=f"delete-{name}", help=f"Remove {name}", type="tertiary"):
                store.delete(name)
                st.rerun()

        st.divider()
        st.caption("Models, in the order they are tried")
        st.markdown("\n".join(f"{i}. {p.name} :gray[{p.model}]" for i, p in enumerate(providers(), 1)))
        if st.button("Clear chat", width="stretch"):
            st.session_state.turns = []
