"""Minimal web UI that handles the pause.   streamlit run app.py"""
import sys
import uuid

import streamlit as st
from langgraph.types import Command

sys.path.insert(0, ".")
from src.scout.graph import build_graph  # noqa: E402

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎")
st.title("🔎 Talent Market Scout")


@st.cache_resource
def get_graph():
    return build_graph()          # one MemorySaver shared across reruns of this process


graph = get_graph()
ss = st.session_state
ss.setdefault("thread", str(uuid.uuid4())); ss.setdefault("result", None)
cfg = {"configurable": {"thread_id": ss.thread}}


def advance(value=None, inputs=None):
    with st.spinner("Working… (searching postings and analysing; this can take a minute)"):
        ss.result = graph.invoke(inputs if inputs is not None else Command(resume=value), cfg)


if ss.result is None:
    with st.form("request"):
        role = st.text_input("Role", placeholder="Data Analyst")
        location = st.text_input("Location", placeholder="Bangalore")
        c1, c2, c3 = st.columns(3)
        seniority = c1.text_input("Seniority (optional)")
        remote = c2.text_input("Remote / on-site (optional)")
        currency = c3.text_input("Currency (optional)")
        approve = st.checkbox("Let me review the search plan before fetching")
        if st.form_submit_button("Build brief") and role and location:
            advance(inputs={"role": role, "location": location, "seniority": seniority, "remote": remote,
                            "currency": currency, "approve_plan": approve})
            st.rerun()
else:
    intr = ss.result.get("__interrupt__")
    if intr:
        payload = intr[0].value
        if payload["type"] == "clarify":
            st.info("I need a little more information to search accurately.")
            with st.form("clarify"):
                answers = [st.text_input(q, key=f"q{i}") for i, q in enumerate(payload["questions"])]
                if st.form_submit_button("Continue"):
                    advance(answers); st.rerun()
        else:
            st.info("Here is the search plan. Approve it or describe changes.")
            st.json(payload["plan"])
            with st.form("plan"):
                fb = st.text_input("Changes (leave empty to approve)")
                if st.form_submit_button("Continue"):
                    advance(fb or "ok"); st.rerun()
    else:
        st.markdown(ss.result["markdown"])
        st.download_button("Download JSON", ss.result["brief"] and __import__("json").dumps(ss.result["brief"], indent=2),
                           "brief.json", "application/json")
        if st.button("New request"):
            ss.result, ss.thread = None, str(uuid.uuid4()); st.rerun()
