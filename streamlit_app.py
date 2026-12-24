import streamlit as st
from app.agent import run_research

st.set_page_config(page_title="LangGraph Research Agent", layout="wide")
st.title("LangGraph Research Agent")

query = st.text_area("Research question", placeholder="Tell me about Dynamic Backtracking AI and LLMs")

if st.button("Run Research", type="primary") and query.strip():
    with st.spinner("Researching across Pinecone RAG, arXiv, and SerpAPI..."):
        result = run_research(query.strip())

    st.caption(f"Tools used: {', '.join(result['tools_used']) or 'none'}")
    report = result.get("report") or {}
    if report:
        st.subheader("Introduction")
        st.write(report.get("introduction", ""))
        st.subheader("Main Body")
        st.write(report.get("main_body", ""))
        st.subheader("Conclusion")
        st.write(report.get("conclusion", ""))
        st.subheader("Sources")
        sources = report.get("sources", "")
        if isinstance(sources, list):
            for src in sources:
                st.markdown(f"- {src}")
        else:
            st.write(sources)
    else:
        st.write(result.get("formatted_report", ""))
