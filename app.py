"""DataInsight AI - entry point.

Run with:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(
    page_title="DataInsight AI",
    page_icon=":material/insights:",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": "DataInsight AI - Turn Raw Data Into Intelligent Decisions."},
)

from modules import state, ui  # noqa: E402  (set_page_config must run first)
from modules.visualization import register_theme  # noqa: E402

state.init()
register_theme()

# Shareable demo link: ?demo=sample opens the app with the sample dataset loaded
if st.query_params.get("demo") == "sample" and not state.has_data():
    ui.load_sample_dataset()

pages = [st.Page(path, title=title, icon=icon, default=(i == 0)) for i, (path, title, icon) in enumerate(ui.PAGES)]
navigation = st.navigation(pages, position="hidden")

ui.inject_css()
ui.render_sidebar()
navigation.run()
