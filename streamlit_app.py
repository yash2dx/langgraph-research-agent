import os

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

# Make Streamlit Cloud secrets visible to app/config.py (skipped if no secrets file)
if st.secrets.load_if_toml_exists():
    for key, value in st.secrets.items():
        os.environ[key] = str(value)

from app.agent import build_graph, run_research

st.set_page_config(page_title="LangGraph Research Agent", layout="wide")
st.title("LangGraph Research Agent")

# Runs once per browser session; survives Streamlit reruns
if "graph" not in st.session_state:
    st.session_state.graph = build_graph()
    st.session_state.chat_history = []


def show_report(result):
    st.caption(f"Tools used: {', '.join(result['tools_used']) or 'none'}")
    report = result.get("report") or {}
    if not report:
        st.write(result.get("formatted_report", ""))
        return
    for title, key in [("Introduction", "introduction"), ("Main Body", "main_body"),
                       ("Conclusion", "conclusion"), ("Sources", "sources")]:
        st.subheader(title)
        value = report.get(key, "")
        if isinstance(value, list):
            value = "\n".join(f"- {v}" for v in value)
        st.markdown(value)


for msg in st.session_state.chat_history:
    if isinstance(msg, HumanMessage):
        st.chat_message("user").write(msg.content)
    else:
        with st.chat_message("assistant"):
            show_report(msg.additional_kwargs["result"])

query = st.chat_input("Ask a research question")

if query and query.strip():
    st.chat_message("user").write(query)
    with st.chat_message("assistant"):
        with st.spinner("Researching..."):
            result = run_research(query, st.session_state.chat_history, st.session_state.graph)
        show_report(result)
    st.session_state.chat_history += [
        HumanMessage(content=query),
        AIMessage(content=result["formatted_report"], additional_kwargs={"result": result}),
    ]