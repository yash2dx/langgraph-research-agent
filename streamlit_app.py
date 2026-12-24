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


query = st.text_area("Research question", placeholder="Tell me about Dynamic Backtracking AI and LLMs")

if st.button("Run Research", type="primary") and query.strip():
    with st.spinner("Researching across Pinecone RAG, arXiv, and SerpAPI..."):
        result = run_research(query.strip(), st.session_state.chat_history, st.session_state.graph)
    st.session_state.chat_history += [
        HumanMessage(content=query.strip()),
        AIMessage(content=result["formatted_report"], additional_kwargs={"result": result}),
    ]

history = st.session_state.chat_history
pairs = list(zip(history[::2], history[1::2]))

if pairs:
    question, answer = pairs[-1]
    st.markdown(f"**{question.content}**")
    show_report(answer.additional_kwargs["result"])

    if len(pairs) > 1:
        st.divider()
        st.caption("Previous questions")
        for old_q, old_a in reversed(pairs[:-1]):
            with st.expander(old_q.content):
                show_report(old_a.additional_kwargs["result"])