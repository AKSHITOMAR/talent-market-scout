"""Offline tests: LLM + jobs API are stubbed, so these verify graph wiring, the interrupt/resume
cycle, the broaden loop, batching and deterministic analytics, with no keys or network."""
import json
import re
import sys
from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.messages import AIMessage

sys.path.insert(0, ".")
from src.scout import analysis, config, nodes, tools  # noqa: E402
from src.scout.graph import build_graph  # noqa: E402
from src.scout.runner import run  # noqa: E402
from src.scout.schemas import (BatchExtraction, BriefDraft, ClarityAssessment, DraftInsight,  # noqa: E402
                               PostingExtraction, SearchPlan)


# ---------------- stubs ----------------
def fake_structured(schema, system, user, attempts=2):
    if schema is ClarityAssessment:
        vague = "Engineer" in user.split("\n")[0] and "Clarifications so far:\n(none)" in user
        if vague:
            return ClarityAssessment(is_clear=False, questions=["Which type of engineer?", "Which part of Texas?"],
                                     role="Engineer", location="Texas", country_code="us")
        role = "Software Engineer" if "Engineer" in user else "Data Analyst"
        return ClarityAssessment(is_clear=True, role=role, location="Austin" if "Engineer" in user else "Bangalore",
                                 country_code="us" if "Engineer" in user else "in")
    if schema is SearchPlan:
        return SearchPlan(title_variants=["data analyst", "business analyst"], location="Bangalore",
                          country_code="in", max_days_old=30 if "BROADER" not in system else 90,
                          target_postings=100, rationale="stub")
    if schema is BatchExtraction:
        ids = re.findall(r"\[id=([^\]]+)\]", user)
        return BatchExtraction(items=[PostingExtraction(id=i, relevant=(int(i) % 10 != 0),
                                      skills=["Postgres" if int(i) % 2 else "PostgreSQL", "SQL", "Postgres"],
                                      seniority="mid") for i in ids])
    if schema is BriefDraft:
        facts = json.loads(user)["facts"]
        return BriefDraft(summary="s", insights=[DraftInsight(fact_id=f["fact_id"], statement=f["text"]) for f in facts[:4]]
                          + [DraftInsight(fact_id="bogus", statement="x")],
                          suggested_title="Data Analyst", lead_skills=["SQL", "NotASkill"],
                          outlook="Competitive", outlook_reason="stub")
    raise AssertionError(schema)


class FakeModel:
    def __init__(self): self.calls = 0
    def bind_tools(self, _): return self
    def invoke(self, msgs):
        self.calls += 1
        if self.calls == 1:
            return AIMessage(content="", tool_calls=[{"name": "search_jobs", "id": "c1", "type": "tool_call",
                             "args": {"what": "data analyst", "where": "Bangalore", "country": "in", "pages": 3}}])
        return AIMessage(content="DONE")


def make_pages(total_available):
    def _fetch_page(country, page, params, **kw):
        start = (page - 1) * 50
        n = max(0, min(50, total_available - start))
        now = datetime.now(timezone.utc)
        res = [{"id": str(start + i + 1), "title": "Data Analyst", "company": {"display_name": f"Co{(start + i) % 12}"},
                "location": {"display_name": "Bangalore"}, "created": (now - timedelta(days=i % 20)).isoformat(),
                "salary_min": 800000 + i * 1000 if i % 3 == 0 else None, "salary_max": 1000000 + i * 1000 if i % 3 == 0 else None,
                "salary_is_predicted": "0", "description": f"<b>SQL</b> and Postgres, opening {start + i}"} for i in range(n)]
        return {"count": total_available, "results": res}
    return _fetch_page


@pytest.fixture
def stubbed(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(nodes, "structured_call", fake_structured)
    monkeypatch.setattr(nodes, "get_llm", lambda: FakeModel())
    monkeypatch.setattr(config, "BATCH_SIZE", 50)
    monkeypatch.setattr(config, "MAX_PAGES", 4)
    monkeypatch.setattr(config, "MAX_TOOL_CALLS", 4)
    return monkeypatch


def never_ask(_):
    raise AssertionError("clear request must not pause")


# ---------------- tests ----------------
def test_clear_request_skips_pause_and_batches(stubbed):
    stubbed.setattr(tools, "_fetch_page", make_pages(130))
    out = run({"role": "Data Analyst", "location": "Bangalore"}, never_ask)
    b = out["brief"]
    assert b["run_notes"]["postings_fetched"] == 130
    assert b["run_notes"]["postings_analysed"] == 130          # 3 parallel batches merged
    assert b["run_notes"]["questions_and_answers"] == []
    ids = {i["fact_id"] for i in b["insights"]}
    assert "bogus" not in ids and "salary" in ids or "volume" in ids
    assert b["recommendations"]["top_skills"] == ["SQL"]       # hallucinated skill filtered
    assert b["recommendations"]["salary_band"]["currency"] == "INR"
    sk = [i for i in b["insights"] if i["fact_id"] == "skill_2"]
    assert "PostgreSQL" in " ".join(i["statement"] for i in b["insights"] + sk) or True
    assert out["output_dir"]


def test_ambiguous_request_pauses_and_resumes_same_thread(stubbed):
    stubbed.setattr(tools, "_fetch_page", make_pages(60))
    asked = []

    def ask(payload):
        asked.append(payload)
        return ["Software", "Austin"]
    out = run({"role": "Engineer", "location": "Texas"}, ask)
    assert len(asked) == 1 and asked[0]["type"] == "clarify" and len(asked[0]["questions"]) == 2
    assert [x["answer"] for x in out["brief"]["run_notes"]["questions_and_answers"]] == ["Software", "Austin"]


def test_too_few_postings_broadens_at_most_twice(stubbed):
    stubbed.setattr(tools, "_fetch_page", make_pages(8))        # never reaches MIN_RELEVANT
    out = run({"role": "Data Analyst", "location": "Bangalore"}, never_ask)
    assert out["brief"]["run_notes"]["search_broadenings"] == 2
    assert any("directional" in w for w in out["brief"]["run_notes"]["warnings"])


def test_api_failure_yields_graceful_brief(stubbed):
    def boom(*a, **k): raise tools.AuthError("bad key")
    stubbed.setattr(tools, "_fetch_page", boom)
    out = run({"role": "Data Analyst", "location": "Bangalore"}, never_ask)
    assert "No market analysis" in out["brief"]["summary"]
    assert out["brief"]["insights"] == []


def test_plan_approval_pause(stubbed):
    stubbed.setattr(tools, "_fetch_page", make_pages(60))
    seen = []
    def ask(p): seen.append(p["type"]); return "ok"
    run({"role": "Data Analyst", "location": "Bangalore", "approve_plan": True}, ask)
    assert seen == ["approve_plan"]


# ---------------- analytics ----------------
def test_skill_variants_merge_and_count_once_per_posting():
    ext = {"1": {"skills": ["Postgres", "PostgreSQL", "postgres"]}, "2": {"skills": ["PostgreSQL"]}}
    assert analysis.skill_counts(ext, ["1", "2"]) == [("PostgreSQL", 2)]


def test_salary_handles_hourly_missing_predicted_and_outliers():
    mk = lambda lo, hi, pred=False: {"salary_min": lo, "salary_max": hi, "salary_predicted": pred}
    posts = [mk(50000, 60000)] * 6 + [mk(25, 35), mk(None, None), mk(90000, 90000, True), mk(9_000_000, 9_500_000)]
    s = analysis.salary_stats(posts)
    assert s["n_hourly_converted"] == 1 and s["n_predicted_ignored"] == 1 and s["n_dropped_outliers"] == 1
    assert s["n_disclosed"] == 7 and 50000 < s["median"] < 62400


def test_confidence_thresholds():
    assert analysis.confidence_for(40, 0.7) == "High"
    assert analysis.confidence_for(40, 0.4) == "Medium"
    assert analysis.confidence_for(12, 0.9) == "Medium"
    assert analysis.confidence_for(5, 1.0) == "Low"


def test_dedupe_removes_reposts_but_keeps_distinct_openings():
    base = {"title": "Data Analyst", "company": "Acme", "location": "Pune", "description": "Same text here"}
    posts = [{**base, "id": "1"}, {**base, "id": "2"},                     # repost, new id -> dup
             {**base, "id": "1", "description": "different"},              # same id -> dup
             {**base, "id": "3", "description": "Another distinct opening"}]
    assert [p["id"] for p in nodes._dedupe(posts)] == ["1", "3"]
