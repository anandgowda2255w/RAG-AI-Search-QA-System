"""Start the web app with: streamlit run app.py"""

import streamlit as st

from rag import demo
from rag.storage import open_store
from rag.workspaces import workspace_for
from ui import chat, sidebar, theme, lab

st.set_page_config(page_title="Grounded RAG", page_icon="📚", layout="centered")
theme.apply()
if demo.enabled():
    st.sidebar.success("Synthetic demo · 架空データ")
    store = st.cache_resource(demo.Demo)()
    st.sidebar.caption("Read only · Set RAG_WORKSPACES for a private library")
else:
    key = st.sidebar.text_input("Library access key", type="password")
    workspace = workspace_for(key)
    if not workspace:
        st.session_state.pop("turns", None)
        st.info("Enter your library access key to continue.")
        st.stop()
    if st.session_state.get("workspace") != workspace:
        st.session_state.pop("turns", None)
        st.session_state.workspace = workspace
    store = st.cache_resource(open_store)(workspace)
    sidebar.render(store)
if lab.navigation(store):
    chat.render(store)
