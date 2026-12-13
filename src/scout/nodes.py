"""Graph nodes and routing functions. Each node returns a *partial state update*."""
import json
import math
import re
from datetime import datetime, timezone

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.types import Send, interrupt

from . import analysis, config, prompts
from .llm import StructuredOutputError, get_llm, structured_call
from .schemas import (BatchExtraction, BriefDraft, ClarityAssessment, HiringOutlook, Insight,
                      MarketBrief, Recommendations, RunNotes, SalaryBand, SearchPlan)
from .tools import ADZUNA_COUNTRIES, run_search, search_jobs


# ============================ Step 1-2: intake, assess, clarify ============================
def intake(state):
    """Entry node: reset counters. (Typed state + defaults live here.)"""
    return {"clarify_rounds": 0, "search_attempts": 0, "plan_revisions": 0, "qa": [],
            "approve_plan": state.get("approve_plan", config.APPROVE_PLAN_DEFAULT)}


def _request_text(state) -> str:
    qa = "\n".join(f"- Q: {x['question']}\n  A: {x['answer']}" for x in state.get("qa", [])) or "(none)"
    return (f"role: {state.get('role') or '(missing)'}\nlocation: {state.get('location') or '(missing)'}\n"
            f"seniority: {state.get('seniority') or '-'}\nremote: {state.get('remote') or '-'}\n"
            f"currency: {state.get('currency') or '-'}\nextra details: {state.get('details') or '-'}\n\n"
            f"Clarifications so far:\n{qa}")


def assess_request(state):
    final = state.get("clarify_rounds", 0) >= config.MAX_CLARIFY_ROUNDS
    note = "\n\nThis is the FINAL round: do not ask more questions; state assumptions." if final else ""
    try:
        res = structured_call(ClarityAssessment, prompts.ASSESS_SYSTEM, _request_text(state) + note)
    except StructuredOutputError as e:  # degrade: proceed with the raw request
        return {"needs_clarification": False, "pending_questions": [],
                "profile": {"role": state.get("role", ""), "location": state.get("location", ""),
                            "country_code": config.DEFAULT_COUNTRY},
                "warnings": [f"Request triage failed ({e}); used the request as typed."]}
    needs = (not res.is_clear) and bool(res.questions) and not final
    out = {"profile": res.model_dump(), "needs_clarification": needs,
           "pending_questions": res.questions if needs else []}
    if not needs and res.assumptions:
        out["assumptions"] = res.assumptions
    return out


def route_after_assess(state) -> str:           # CONDITIONAL EDGE #1: clarify or skip
    return "clarify" if state.get("needs_clarification") else "plan"


def _coerce_answers(raw, questions: list[str]) -> list[str]:
    if isinstance(raw, dict):
        return [str(raw.get(q, "")).strip() for q in questions]
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split("\n") if p.strip()]
        raw = parts if len(questions) > 1 and len(parts) > 1 else [raw]
    raw = [str(a).strip() for a in raw]
    return (raw + [""] * len(questions))[:len(questions)]


def clarify(state):
    """HUMAN-IN-THE-LOOP. interrupt() pauses the run and persists state in the checkpointer.
    On resume (Command(resume=...)) LangGraph re-runs THIS node from the top and interrupt()
    returns the user's answers, so nothing with side effects may precede it."""
    qs = state["pending_questions"]
    raw = interrupt({"type": "clarify", "questions": qs, "round": state.get("clarify_rounds", 0) + 1})
    answers = _coerce_answers(raw, qs)
    return {"qa": [{"question": q, "answer": a or "(no answer)"} for q, a in zip(qs, answers)],
            "clarify_rounds": state.get("clarify_rounds", 0) + 1}


# ============================ Step 3: plan, (approve), fetch, broaden ============================
def _validate_plan(plan: SearchPlan, profile: dict) -> tuple[dict, list[str]]:
    notes = []
    d = plan.model_dump()
    d["country_code"] = d["country_code"].lower().strip()
    if d["country_code"] not in ADZUNA_COUNTRIES:
        fallback = profile.get("country_code", config.DEFAULT_COUNTRY).lower()
        fallback = fallback if fallback in ADZUNA_COUNTRIES else config.DEFAULT_COUNTRY
        notes.append(f"Country '{d['country_code']}' unsupported by the jobs API; used '{fallback}'.")
        d["country_code"] = fallback
    d["title_variants"] = list(dict.fromkeys(t.strip() for t in d["title_variants"] if t.strip()))[:5]
    return d, notes


def plan_search(state):
    prof = state.get("profile", {})
    user = _request_text(state) + f"\n\nNormalised: {json.dumps(prof)}"
    if state.get("plan_feedback"):
        user += f"\n\nUser feedback on the previous plan: {state['plan_feedback']}\nPrevious plan: {json.dumps(state.get('plan'))}"
    try:
        plan = structured_call(SearchPlan, prompts.PLAN_SYSTEM, user)
        d, notes = _validate_plan(plan, prof)
    except StructuredOutputError as e:
        role = prof.get("role") or state.get("role", "")
        d = {"title_variants": [role], "location": prof.get("location", state.get("location", "")),
             "country_code": prof.get("country_code", config.DEFAULT_COUNTRY), "max_days_old": 30,
             "target_postings": 150, "rationale": "Default plan (planner failed)."}
        notes = [f"Search planning failed ({e}); used a default plan."]
    return {"plan": d, "plan_approved": False, "plan_feedback": "", "warnings": notes}


def route_after_plan(state) -> str:
    return "review" if state.get("approve_plan") else "fetch"


def review_plan(state):
    """OPTIONAL 2nd PAUSE: user approves the plan or sends free-text edits."""
    decision = interrupt({"type": "approve_plan", "plan": state["plan"]})
    text = str(decision.get("feedback", "") if isinstance(decision, dict) else decision).strip()
    if text.lower() in {"", "ok", "yes", "y", "approve", "approved", "looks good"}:
        return {"plan_approved": True}
    return {"plan_feedback": text, "plan_revisions": state.get("plan_revisions", 0) + 1}


def route_after_review(state) -> str:
    return "fetch" if state.get("plan_approved") or state.get("plan_revisions", 0) >= 2 else "replan"


def _dedupe(postings: list[dict]) -> list[dict]:
    seen, out = set(), []
    for p in postings:
        norm = lambda s: re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()
        # id match, OR same title+company+location+opening of the text (a repost / cross-listing)
        keys = {("id", p["id"]), ("sig", norm(p["title"]), norm(p["company"]), norm(p["location"]),
                                  norm(p.get("description", ""))[:80])}
        if keys & seen:
            continue
        seen |= keys
        out.append(p)
    return out


def _title_match(title: str, variants: list[str]) -> bool:
    """Cheap relevance heuristic used ONLY for the 'enough postings?' routing decision."""
    stop = {"and", "of", "the", "for", "in", "a", "an"}
    toks = {t for t in re.findall(r"[a-z0-9+#]+", title.lower()) if t not in stop}
    for v in variants:
        vt = {t for t in re.findall(r"[a-z0-9+#]+", v.lower()) if t not in stop}
        if vt and len(vt & toks) / len(vt) >= 0.6:
            return True
    return False


def fetch(state):
    """Tool calling: the MODEL decides which calls to make via the bound search_jobs tool."""
    plan = state["plan"]
    model = get_llm().bind_tools([search_jobs])
    msgs = [SystemMessage(content=prompts.FETCH_SYSTEM),
            HumanMessage(content=f"Plan:\n{json.dumps(plan)}\nAttempt {state.get('search_attempts', 0) + 1}.")]
    new, errors, fatal, total, calls_made = [], [], False, 0, 0

    def absorb(artifact: dict):
        nonlocal fatal, total
        new.extend(artifact.get("postings", []))
        total = max(total, artifact.get("total", 0))
        if artifact.get("error"):
            errors.append(f"Jobs API: {artifact['error']} (query '{artifact['query']['what']}')")
            fatal = fatal or artifact.get("error_kind") == "auth"

    try:
        for _round in range(2):
            ai = model.invoke(msgs)
            if not ai.tool_calls:
                break
            msgs.append(ai)
            for tc in ai.tool_calls:
                if calls_made >= config.MAX_TOOL_CALLS:
                    msgs.append(ToolMessage(content="skipped: call budget used", tool_call_id=tc["id"]))
                    continue
                calls_made += 1
                tm = search_jobs.invoke(tc)           # ToolMessage with .artifact = full postings
                msgs.append(tm)
                absorb(tm.artifact or {})
            if fatal:
                break
    except Exception as e:
        errors.append(f"Tool-calling step failed: {e}")
    if calls_made == 0 and not fatal:                 # model made no calls: deterministic fallback
        errors.append("Model made no tool calls; ran the plan's title variants directly.")
        pages = max(1, min(4, math.ceil(plan["target_postings"] / 50 / max(1, len(plan["title_variants"])))))
        for t in plan["title_variants"][:config.MAX_TOOL_CALLS]:
            _, art = run_search(t, plan["location"], plan["country_code"], plan["max_days_old"], pages)
            absorb(art)
            if fatal:
                break

    merged = _dedupe(state.get("postings", []) + new)
    return {"postings": merged, "api_total": max(total, state.get("api_total", 0)),
            "relevant_count": sum(_title_match(p["title"], plan["title_variants"]) for p in merged),
            "fatal_fetch_error": fatal, "warnings": errors}


def route_after_fetch(state) -> str:            # CONDITIONAL EDGE #2: enough postings, or fetch again
    if state.get("fatal_fetch_error"):
        return "no_data"
    if state.get("relevant_count", 0) >= config.MIN_RELEVANT:
        return "analyse"
    if state.get("search_attempts", 0) < config.MAX_RETRIES:
        return "broaden"
    return "analyse" if state.get("postings") else "no_data"   # retries used up: continue + say so


def broaden(state):
    n = state.get("search_attempts", 0) + 1
    old = state["plan"]
    user = (f"Attempt {n} of {config.MAX_RETRIES}. Only {state.get('relevant_count', 0)} relevant "
            f"postings found (need {config.MIN_RELEVANT}).\nPrevious plan: {json.dumps(old)}")
    try:
        new = structured_call(SearchPlan, prompts.BROADEN_SYSTEM, user)
        d, notes = _validate_plan(new, state.get("profile", {}))
        d["country_code"] = old["country_code"]
        d["max_days_old"] = max(d["max_days_old"], old["max_days_old"])
        d["title_variants"] = list(dict.fromkeys(old["title_variants"] + d["title_variants"]))[:6]
    except StructuredOutputError:
        d = {**old, "max_days_old": min(old["max_days_old"] * 3, 180)}
        d["rationale"] = "Fallback broadening: longer date window."
        notes = []
    return {"plan": d, "search_attempts": n, "warnings": notes,
            "assumptions": [f"Search broadened (attempt {n}/{config.MAX_RETRIES}): {d['rationale']}"]}


# ============================ Step 4: analyse in batches ============================
def prepare(state):
    posts = sorted(state["postings"], key=lambda p: p.get("created") or "", reverse=True)
    warn = []
    if len(posts) > config.MAX_POSTINGS:
        warn.append(f"{len(posts)} postings fetched; analysed the {config.MAX_POSTINGS} most recent.")
        posts = posts[:config.MAX_POSTINGS]
    return {"to_analyse": posts, "warnings": warn}


def fan_out(state):
    """Parallel map step: one Send per batch -> analyse_batch runs concurrently."""
    posts, size = state["to_analyse"], config.BATCH_SIZE
    shared = {"role": state.get("profile", {}).get("role", ""), "plan": state["plan"]}
    return [Send("analyse_batch", {"batch": posts[i:i + size], "idx": i // size, **shared})
            for i in range(0, len(posts), size)]


def analyse_batch(payload):
    batch = payload["batch"]
    lines = [f"[id={p['id']}] title: {p['title']} | company: {p['company']} | {p['location']}\n"
             f"  text: {p['description'][:700]}" for p in batch]
    user = f"Target role: {payload['role']} (variants: {', '.join(payload['plan']['title_variants'])})\n\n" + "\n".join(lines)
    try:
        res = structured_call(BatchExtraction, prompts.EXTRACT_SYSTEM, user)
    except StructuredOutputError as e:
        return {"warnings": [f"Analysis batch {payload['idx']} failed ({len(batch)} postings skipped): {e}"]}
    valid = {p["id"] for p in batch}
    items = [i.model_dump() for i in res.items if i.id in valid]
    out = {"extractions": items}
    if len(items) < len(batch):
        out["warnings"] = [f"Batch {payload['idx']}: model returned {len(items)}/{len(batch)} items."]
    return out


def aggregate(state):
    country = state["plan"]["country_code"]
    stats = analysis.build_stats(state["to_analyse"], state.get("extractions", []), country)
    facts = analysis.build_facts(stats, state.get("api_total", 0))
    warn = []
    if 0 < stats["n_relevant"] < config.MIN_RELEVANT:
        warn.append(f"Only {stats['n_relevant']} relevant postings after {state.get('search_attempts', 0)} "
                    f"broadenings; findings are directional.")
    s = stats["salary"]
    if s["n_hourly_converted"]:
        warn.append(f"{s['n_hourly_converted']} hourly pay figures were annualised (x2080h).")
    if s["n_dropped_outliers"]:
        warn.append(f"{s['n_dropped_outliers']} implausible salary values were dropped as outliers.")
    if s["n_predicted_ignored"]:
        warn.append(f"{s['n_predicted_ignored']} API-estimated (non-employer) salaries were ignored.")
    if 0 < s["n_disclosed"] < 10:
        warn.append(
            f"Salary sample is small: only {s['n_disclosed']} employer-stated "
            "salary records. Treat the salary range as directional, not representative."
        )
    want = (state.get("currency") or state.get("profile", {}).get("currency") or "").upper()
    if want and want != stats["currency"]:
        warn.append(f"Requested currency {want} but postings are in {stats['currency']}; no FX conversion done.")
    return {"stats": stats, "facts": facts, "warnings": warn}


def route_after_aggregate(state) -> str:
    return "write" if state["stats"]["n_relevant"] > 0 else "no_data"


# ============================ Step 5: brief ============================
def _run_notes(state, relevant=0, disclosed=0) -> RunNotes:
    return RunNotes(
        questions_and_answers=state.get("qa", []), api_total_matches=state.get("api_total", 0),
        postings_fetched=len(state.get("postings", [])),
        postings_analysed=len({e["id"] for e in state.get("extractions", [])}),
        postings_relevant=relevant, postings_with_disclosed_pay=disclosed,
        search_broadenings=state.get("search_attempts", 0),
        assumptions=list(dict.fromkeys(state.get("assumptions", []))),
        warnings=list(dict.fromkeys(state.get("warnings", []))))


def write_brief(state):
    stats, facts = state["stats"], state["facts"]
    fmap = {f["fact_id"]: f for f in facts}
    skill_opts = [s for s, _ in stats["skills"]]
    sheet = {"role": state["profile"].get("role"), "location": state["profile"].get("location"),
             "facts": [{k: f[k] for k in ("fact_id", "text", "n", "confidence")} for f in facts],
             "skill_options": skill_opts, "common_titles": [t for t, _ in stats["titles"]],
             "seniority_mix": stats["seniority"]}
    try:
        d = structured_call(BriefDraft, prompts.BRIEF_SYSTEM, json.dumps(sheet))
        insights = [Insight(fact_id=i.fact_id, statement=i.statement, confidence=fmap[i.fact_id]["confidence"],
                            postings_behind=fmap[i.fact_id]["n"]) for i in d.insights if i.fact_id in fmap]
        summary, title = d.summary, d.suggested_title
        lead = [s for s in d.lead_skills if s in skill_opts] or skill_opts[:5]
        outlook = HiringOutlook(rating=d.outlook, reason=d.outlook_reason)
    except StructuredOutputError as e:   # degrade to a facts-only brief rather than crash
        insights, lead, title = [], skill_opts[:5], (stats["titles"][0][0] if stats["titles"] else state["profile"]["role"])
        summary = "Automated narrative unavailable; the figures below are computed directly from postings."
        outlook = HiringOutlook(
            rating="Not assessed",
            reason="Narrative model failed; hiring outlook could not be reliably assessed."
        )      
        state_w = [f"Brief writer failed ({e}); facts-only brief produced."]
        state = {**state, "warnings": state.get("warnings", []) + state_w}
    if not insights:  # guarantee every brief carries evidence-backed insights
        insights = [Insight(fact_id=f["fact_id"], statement=f["text"], confidence=f["confidence"],
                            postings_behind=f["n"]) for f in facts[:8]]
    s = stats["salary"]
    band = None
    if s.get("n_disclosed"):
        band = SalaryBand(low=round(s["p25"], -2), high=round(s["p75"], -2), median=round(s["median"], -2),
                          currency=stats["currency"],
                          basis=f"Middle 50% of {s['n_disclosed']} employer-stated salaries, annualised.")
    brief = MarketBrief(
        role=state["profile"].get("role", ""), location=state["profile"].get("location", ""),
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        summary=summary, insights=insights,
        recommendations=Recommendations(suggested_title=title, salary_band=band, top_skills=lead),
        hiring_outlook=outlook, run_notes=_run_notes(state, stats["n_relevant"], s.get("n_disclosed", 0)))
    return {"brief": brief.model_dump()}


def no_data(state):
    """Graceful path: nothing usable was found. Say so rather than inventing a brief."""
    prof, plan = state.get("profile", {}), state.get("plan", {})
    why = "the jobs API could not be reached or rejected the request" if state.get("fatal_fetch_error") \
        else "no relevant postings were found even after broadening the search"
    brief = MarketBrief(
        role=prof.get("role", state.get("role", "")), location=prof.get("location", state.get("location", "")),
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        summary=f"No market analysis is possible: {why}. Treat this role/location as unverified.",
        insights=[],
        recommendations=Recommendations(suggested_title=(plan.get("title_variants") or [prof.get("role", "")])[0],
                                        salary_band=None, top_skills=[]),
        hiring_outlook=HiringOutlook(rating="Hard to fill",
                                     reason="Provisional only: no postings to assess; a niche market is one possible explanation."),
        run_notes=_run_notes(state))
    return {"brief": brief.model_dump()}


def finalize(state):
    from .render import save_outputs
    brief = MarketBrief.model_validate(state["brief"])
    md, path = save_outputs(brief)
    return {"markdown": md, "output_dir": path}
