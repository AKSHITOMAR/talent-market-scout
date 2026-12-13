"""Render the validated MarketBrief to Markdown and write JSON + Markdown to outputs/."""
import json
import re
from pathlib import Path

from .schemas import MarketBrief

ICON = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}


def to_markdown(b: MarketBrief) -> str:
    r, n = b.recommendations, b.run_notes
    L = [f"# Talent Market Brief: {b.role}, {b.location}", f"_Generated {b.generated_at}_", "",
         "## Summary", b.summary, "", f"## Hiring outlook: **{b.hiring_outlook.rating}**",
         b.hiring_outlook.reason, "", "## Insights", "",
         "| Finding | Confidence | Postings |", "|---|---|---|"]
    L += [f"| {i.statement} | {i.confidence} | {i.postings_behind} |" for i in b.insights]
    L += ["", "## Recommendations", f"- **Suggested job title:** {r.suggested_title}"]
    if r.salary_band:
        s = r.salary_band
        L.append(f"- **Salary band:** {s.currency} {s.low:,.0f} to {s.high:,.0f} per {s.period} "
                 f"(median {s.median:,.0f}). _{s.basis}_")
    else:
        L.append("- **Salary band:** not available (no employer-stated pay in the sample).")
    L.append(f"- **Lead the job description with:** {', '.join(r.top_skills) or 'n/a'}")
    L += ["", "## Run notes",
          f"- Postings: {n.postings_fetched} fetched, {n.postings_analysed} analysed, "
          f"{n.postings_relevant} relevant, {n.postings_with_disclosed_pay} with employer-stated pay "
          f"(API reports ~{n.api_total_matches} total matches)",
          f"- Search broadenings: {n.search_broadenings}"]
    if n.questions_and_answers:
        L.append("- Clarifying questions:")
        L += [f"  - Q: {x['question']} -> A: {x['answer']}" for x in n.questions_and_answers]
    if n.assumptions:
        L.append("- Assumptions:"); L += [f"  - {a}" for a in n.assumptions]
    if n.warnings:
        L.append("- Warnings:"); L += [f"  - {w}" for w in n.warnings]
    return "\n".join(L) + "\n"


def save_outputs(b: MarketBrief, root: str = "outputs") -> tuple[str, str]:
    slug = re.sub(r"[^a-z0-9]+", "-", f"{b.role}-{b.location}".lower()).strip("-")[:60]
    d = Path(root) / f"{slug}-{b.generated_at[:19].replace(':', '')}"
    d.mkdir(parents=True, exist_ok=True)
    md = to_markdown(b)
    (d / "brief.json").write_text(b.model_dump_json(indent=2), encoding="utf-8")
    (d / "brief.md").write_text(md, encoding="utf-8")
    (d / "questions.json").write_text(json.dumps(b.run_notes.questions_and_answers, indent=2), encoding="utf-8")
    return md, str(d)
