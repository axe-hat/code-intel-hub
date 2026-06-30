"""Streamlit frontend for CodeIntelHub — 4 tabs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from src.retrieval.retriever import retrieve, get_available_repos
from src.generation.qa_chain import answer_question
from src.generation.code_explainer import explain_code
from src.generation.onboarding import generate_onboarding
from src.generation.incident_analyzer import analyze_incidents, find_patterns
from src.vectorstore.chroma_store import collection_stats

st.set_page_config(page_title="CodeIntelHub", page_icon="<>", layout="wide")
st.title("CodeIntelHub")
st.caption("Ask your codebase anything — RAG for engineering teams")

# Sidebar
with st.sidebar:
    st.header("System Info")
    try:
        stats = collection_stats()
        st.metric("Code Chunks", stats.get("code", 0))
        st.metric("Doc Chunks", stats.get("docs", 0))
        st.metric("Incident Chunks", stats.get("incidents", 0))
        st.metric("Total", stats.get("total_chunks", 0))
    except Exception:
        st.warning("Vector store not initialized. Run the ingestion pipeline first.")

    repos = get_available_repos()
    st.write(f"**Repos indexed:** {len(repos)}")
    for r in repos:
        st.write(f"  - {r}")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "Ask Your Codebase",
    "Code Explorer",
    "Onboarding Mode",
    "Incident Search",
])

# Tab 1: Q&A
with tab1:
    st.subheader("Ask a question about any ingested codebase")

    col1, col2 = st.columns([3, 1])
    with col1:
        question = st.text_input("Question", placeholder="How does Flask handle routing?")
    with col2:
        repo_filter = st.selectbox("Filter by repo", ["All"] + repos, key="qa_repo")

    if st.button("Ask", key="qa_ask") and question:
        repo = repo_filter if repo_filter != "All" else None
        with st.spinner("Searching and generating..."):
            result = answer_question(question, repo=repo)

        st.markdown(f"**Confidence:** {result['confidence']:.1%}")
        st.markdown(f"**Collections searched:** {', '.join(result['collections_searched'])}")
        st.markdown("---")
        st.markdown(result["answer"])

        with st.expander(f"Sources ({len(result['sources'])})"):
            for s in result["sources"]:
                loc = f"{s['repo']}/{s['file_path']}" if s.get("file_path") else s.get("repo", "")
                if s.get("line_start"):
                    loc += f":L{s['line_start']}-L{s['line_end']}"
                st.markdown(f"**[{loc}]** (score: {s['score']:.3f})")
                st.code(s["text"], language="python")

# Tab 2: Code Explorer
with tab2:
    st.subheader("Explore and explain code")

    col1, col2 = st.columns([3, 1])
    with col1:
        explain_query = st.text_input("What to explain?", placeholder="Flask's request context")
    with col2:
        explain_repo = st.selectbox("Repo", ["All"] + repos, key="explain_repo")

    if st.button("Explain", key="explain_btn") and explain_query:
        repo = explain_repo if explain_repo != "All" else None
        with st.spinner("Finding and explaining..."):
            result = explain_code(explain_query, repo=repo)

        if result.get("code"):
            loc = f"{result.get('repo', '')}/{result.get('file_path', '')}"
            if result.get("line_start"):
                loc += f":L{result['line_start']}-L{result['line_end']}"
            st.markdown(f"**Source:** `{loc}`")
            st.markdown(f"**Confidence:** {result['confidence']:.1%}")
            st.code(result["code"], language="python")
            st.markdown("---")
            st.markdown(result["explanation"])
        else:
            st.warning(result.get("explanation", "No code found."))

# Tab 3: Onboarding
with tab3:
    st.subheader("Generate an onboarding guide for new engineers")

    if repos:
        onboard_repo = st.selectbox("Select repository", repos, key="onboard_repo")

        if st.button("Generate Onboarding Guide", key="onboard_btn"):
            with st.spinner(f"Generating onboarding guide for {onboard_repo}..."):
                result = generate_onboarding(onboard_repo)

            st.markdown(f"**Files analyzed:** {result['files_analyzed']}")
            st.markdown("---")
            st.markdown(result["guide"])
    else:
        st.info("No repos indexed yet. Run the ingestion pipeline first.")

# Tab 4: Incidents
with tab4:
    st.subheader("Search and analyze past incidents")

    incident_query = st.text_input(
        "Question about incidents",
        placeholder="What caused the payment service timeout?",
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Search Incidents", key="incident_search") and incident_query:
            with st.spinner("Analyzing incidents..."):
                result = analyze_incidents(incident_query)

            st.markdown(f"**Incidents found:** {result['incidents_found']}")
            st.markdown(f"**Confidence:** {result['confidence']:.1%}")
            st.markdown("---")
            st.markdown(result["analysis"])

            if result.get("incidents"):
                with st.expander("Matching incidents"):
                    for inc in result["incidents"]:
                        st.markdown(
                            f"- **{inc['name']}** ({inc['severity']}, {inc['date']}) "
                            f"— score: {inc['score']:.3f}"
                        )

    with col2:
        if st.button("Find Patterns", key="pattern_btn"):
            with st.spinner("Analyzing patterns across all incidents..."):
                result = find_patterns()

            st.markdown(f"**Incidents analyzed:** {result['incidents_analyzed']}")
            st.markdown("---")
            st.markdown(result["analysis"])
