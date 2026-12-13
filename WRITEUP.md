# Talent Market Scout Agent: Write-up
*(Edit this in your own words before submitting. Everything here reflects the code as built.)*

## Architecture
A LangGraph `StateGraph` over a typed `ScoutState` (`state.py`). Inputs (role, location, optional details) feed
`assess_request`, which produces a normalised `profile`. Planning outputs a `plan`; fetching fills `postings`
(deduplicated, accumulating across broadenings), `api_total` and `relevant_count`. Analysis writes `extractions`
(an append-reducer field, so parallel `Send` branches merge safely) and then `stats` and `facts`; the brief is written into `brief`.
`qa`, `assumptions` and `warnings` are append-only audit trails that become the brief's run notes.

Routing is done by conditional edges in the graph, not inside nodes: (1) clarify or skip, (2) enough postings, broaden,
or continue (and `no_data` for fatal errors). I split **LLM labelling from deterministic computation**: the model
labels postings; Python computes every number. That makes figures traceable and testable, and confidence tags
reproducible (thresholds in `analysis.confidence_for`: High ≥30 postings and ≥0.6 consistency; Medium ≥10 and ≥0.3).
I chose these because below ~10 postings a median/percentage is easily swung by one posting, and ~30 is a common
rule-of-thumb for stable proportions. They are judgement calls, not tuned values.

## Human-in-the-loop
`assess_request` decides whether the request is ambiguous. If so, `clarify` calls `interrupt({questions})`; the
checkpointer (`MemorySaver`) stores state under the `thread_id`. The caller (CLI/Streamlit) shows the questions and
resumes with `graph.invoke(Command(resume=answers), same_thread_config)`. The node re-executes from its start, `interrupt()`
returns the answers, they're appended to `qa`, and control goes back to `assess_request`, which can ask again once
(max 2 rounds) before proceeding with explicitly recorded assumptions. This handles vague answers without looping forever.
An optional second pause lets the user approve or edit the search plan.

## Failure modes (honest)
- Adzuna gives short description snippets, so skills are under-counted; shares are lower bounds.
- The fetched set is the API's top results, not a random sample, so employer concentration and skill shares are biased.
- Relevance and skill extraction rely on the LLM; borderline titles can be misclassified and skill naming can still
  vary beyond my alias list (no fuzzy merging).
- The hiring outlook has no supply-side data; it is a demand-side inference and can be wrong, which the brief states.
- Salary: pay disclosure is low in many markets, hourly-vs-annual detection is a threshold heuristic, and there is no FX conversion.
- The "enough postings?" check uses a cheap title-token match, which can disagree with the LLM's later relevance labels.
- In the no-data case the schema forces one of three outlooks, so I return "Hard to fill" labelled *provisional*; this is a compromise.
- `MemorySaver` loses paused runs on restart. Tests stub the LLM, so prompt quality is only verified by manual runs.

## What's next
Long-term memory via a LangGraph `Store` (remember currency/location preferences); fetch full job descriptions or use a second
source for richer skills; FX conversion; evaluation set of roles with hand-labelled relevance to measure precision; a
persistent checkpointer (SQLite/Postgres) and deployment; streaming progress to the UI; fuzzy skill normalisation.
