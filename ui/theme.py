import streamlit as st

CSS = """<style>
h1 {letter-spacing: -0.02em}
.answer {font-size: 1.05rem; line-height: 1.75}
.answer sup {background: #0f766e; color: white; border-radius: 4px; padding: 1px 5px; margin: 0 2px; font-size: .7em}
.passage {font-size: .9rem; line-height: 1.65; white-space: pre-wrap}
.passage mark {background: #fde68a; color: #1c1917; padding: 1px 2px; border-radius: 3px}
</style>"""


def apply() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
