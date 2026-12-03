"""Start the web app with: streamlit run app.py"""
import streamlit as st

from rag.storage import open_store
from ui import chat, sidebar, theme

st.set_page_config(page_title="Grounded RAG", page_icon="📚", layout="centered")
theme.apply()
store = st.cache_resource(open_store)()
sidebar.render(store)
chat.render(store)
