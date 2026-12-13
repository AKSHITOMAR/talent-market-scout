# Talent Market Scout Agent — Technical Write-up

## 1. Architecture

Talent Market Scout is a LangGraph-based agent that generates evidence-based talent market briefs using job posting data.

The workflow uses a typed `ScoutState` and separates the process into request assessment, planning, fetching, analysis, and brief generation. Adzuna provides job posting data, while Google Gemini supports request understanding, search planning, relevance assessment, and information extraction.

The system separates LLM-based interpretation from deterministic computation: the model identifies relevant information, while Python calculates posting counts, employer concentration, salary statistics, skill frequencies, and confidence levels. This makes numerical results reproducible and easier to test.

## 2. Human-in-the-Loop

Ambiguous requests trigger a clarification step using LangGraph's `interrupt()` mechanism. The graph pauses, presents questions to the user, and resumes using the same thread configuration after receiving answers.

Clarifications and assumptions are recorded in the run notes. The system limits clarification rounds to prevent endless loops. Users can also review or modify the proposed search plan when the optional approval step is enabled.

## 3. Data Processing and Reliability

- Job postings are deduplicated before analysis.
- Relevant postings are separated from the broader fetched set.
- Salary calculations use employer-disclosed values; API-estimated salaries are excluded.
- Hourly and annual salary values are handled using a heuristic.
- Confidence labels communicate the strength of the available evidence.
- Salary samples with fewer than 10 disclosed records are explicitly flagged as limited and directional.
- Skill frequencies are treated as lower bounds because job descriptions may contain truncated snippets.
- Hiring outlook is demand-side only; the system does not have candidate-supply or applicant data. When evidence is insufficient, it can return **Not assessed** rather than making an unsupported conclusion.

If model-based tool calling fails, the system can use a deterministic title-variant fallback and records a warning so the limitation is visible in the report.

## 4. Limitations and Failure Modes

- Adzuna results are not a random sample of the entire job market.
- Short descriptions can lead to under-extraction of skills.
- LLM-based relevance classification and skill extraction may produce errors.
- Salary disclosure is limited, and hourly-to-annual conversion relies on a heuristic.
- No foreign-exchange conversion is currently implemented.
- `MemorySaver` does not preserve paused runs after an application restart.
- Tests use stubbed LLM responses, so real model quality also requires manual evaluation.

## 5. Testing and Future Improvements

The project currently has **9 passing tests** covering core graph and processing behaviour.

Future improvements include persistent checkpointing with SQLite/PostgreSQL, richer job descriptions or additional data sources, currency conversion, fuzzy skill normalisation, a labelled evaluation dataset, and deployment with streaming progress updates.

