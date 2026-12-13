# Talent Market Scout Agent

A human-in-the-loop agent built with **LangGraph + LangChain** that turns a hiring request
(e.g. *"Data Analyst, Bangalore"*) into an evidence-backed market brief: demand, pay, skills,
recommendations and a hiring outlook. Live postings come from the **Adzuna** jobs API.

## What it does
1. **Intake** the request into typed state.
2. **Triage**: an LLM decides if the request is clear. If not, the graph **pauses** (`interrupt()`),
   asks 1-3 questions, and **resumes** (`Command(resume=...)`) on the same thread.
3. **Plan** a search (title variants, location, country, date window, target volume). *Optional 2nd pause:
   approve or edit the plan.*
4. **Fetch** via tool calling: `search_jobs` is a `@tool` bound to the model, which decides the calls. Results are deduplicated.
   Too few relevant postings → **broaden and refetch (max 2×)**, then continue and say so.
5. **Analyse in parallel batches** (LangGraph `Send`): the LLM extracts relevance, skills and seniority per posting.
6. **Compute** all numbers in plain Python (median/IQR pay, disclosure rate, skill counts, employers, recency).
7. **Write the brief** with Pydantic structured output → JSON + Markdown.

```mermaid
flowchart TD
  S([start]) --> I[intake] --> A[assess_request]
  A -- unclear --> C[/clarify: interrupt/] --> A
  A -- clear --> P[plan_search]
  P -. optional .-> R[/review_plan: interrupt/] --> P
  P --> F[fetch: LLM + search_jobs tool]
  R --> F
  F -- too few, retries left --> B[broaden] --> F
  F -- enough or retries used --> PR[prepare]
  F -- API down / zero postings --> N[no_data]
  PR -- Send x N batches --> AB[analyse_batch] --> AG[aggregate]
  AG -- relevant>0 --> W[write_brief] --> FIN[finalize] --> E([end])
  AG -- relevant=0 --> N --> FIN
```
(`python -c "from src.scout.graph import build_graph; print(build_graph().get_graph().draw_mermaid())"` prints the real one.)

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # add ADZUNA_APP_ID/KEY (free: developer.adzuna.com) and one LLM key
```
Choose a provider with `LLM_PROVIDER` (`anthropic` | `openai` | `google`) and optionally `LLM_MODEL`, `FALLBACK_MODEL`.

## Run
```bash
python main.py "Data Analyst" "Bangalore"                 # CLI; asks questions in the terminal if needed
python main.py "Engineer" "Texas" --approve-plan          # triggers the clarify pause (+ plan approval pause)
streamlit run app.py                                      # minimal web UI that handles the pause
python run_samples.py                                     # regenerates samples/ (the two required runs)
pytest                                                    # offline tests (LLM + API stubbed, no keys needed)
```
Outputs land in `outputs/<role>-<location>-<time>/` as `brief.json`, `brief.md`, `questions.json`.

## Key design decisions
- **LLM extracts, Python computes.** The model only labels each posting (relevant? skills? seniority?). Every
  number (counts, medians, percentages) is computed deterministically, so each figure traces to postings.
- **Confidence tags are code, not vibes.** `High` = ≥30 supporting postings and consistency ≥0.6; `Medium` = ≥10 and ≥0.3;
  else `Low`. Consistency is the share of postings that agree (skills) or `1 − IQR/median` (pay). The LLM must tie each insight to a `fact_id`;
  the confidence and posting count are then overwritten from the fact sheet, so the model cannot inflate them.
- **Salary hygiene.** Adzuna's *predicted* salaries are ignored (not employer-stated); hourly figures are annualised (×2080);
  outliers beyond 5× from the median are dropped; no FX conversion is attempted (a mismatch is flagged in run notes).
- **Skills** are counted once per posting and merged through a canonical alias map (`Postgres`/`PostgreSQL`, `Power BI`/`PowerBI`, …).
- **Failure handling.** API calls retry with exponential backoff on 429/5xx/timeouts; auth errors fail fast to a graceful "no data" brief;
  structured output retries, then uses `FALLBACK_MODEL`; a failed batch is skipped and reported, not fatal.
- **Resume semantics.** `interrupt()` re-runs its node from the top on resume, so the `clarify` node does nothing before it.

## Known limitations
- Adzuna returns a **truncated description snippet**, so skills are only as complete as the snippet.
- Sample is the API's top results for each query, not a random sample of the market; employer/skill shares are biased accordingly.
- No candidate-supply data, so the **hiring outlook is inferred from demand-side signals only** and is labelled so.
- Relevance is judged by the LLM per posting; it can be wrong on borderline titles.
- `MemorySaver` is in-process: a paused run is lost if the process restarts (use SqliteSaver/PostgresSaver in production).
- Adzuna country coverage is limited (see `tools.ADZUNA_COUNTRIES`).
