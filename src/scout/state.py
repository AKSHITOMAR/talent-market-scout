"""Typed graph state. Fields with a reducer (Annotated[..., operator.add]) are *appended to*
by nodes (and by parallel Send branches); all other fields are overwritten."""
import operator
from typing import Annotated, TypedDict


class ScoutState(TypedDict, total=False):
    # ---- inputs (Step 1) ----
    role: str
    location: str
    seniority: str
    remote: str
    currency: str
    details: str
    approve_plan: bool            # enables the optional 2nd pause

    # ---- clarification (Step 2) ----
    profile: dict                 # normalised request produced by assess_request
    needs_clarification: bool     # drives the clarify-or-skip routing edge
    pending_questions: list[str]  # the 1-3 questions shown to the user
    clarify_rounds: int
    qa: Annotated[list[dict], operator.add]   # [{"question","answer"}] audit trail -> run notes

    # ---- search plan (Step 3) ----
    plan: dict
    plan_feedback: str
    plan_approved: bool
    plan_revisions: int

    # ---- retrieval ----
    postings: list[dict]          # deduplicated postings (accumulates across broadenings)
    api_total: int                # total matches the API says exist (market size)
    relevant_count: int           # cheap title-match estimate used by the routing edge
    search_attempts: int          # number of broadenings so far (max 2)
    fatal_fetch_error: bool       # e.g. bad API key: retrying is pointless

    # ---- analysis (Step 4) ----
    to_analyse: list[dict]
    extractions: Annotated[list[dict], operator.add]  # filled in parallel by Send branches
    stats: dict                   # deterministic numbers computed in Python
    facts: list[dict]             # citable facts: id, text, n, confidence

    # ---- output (Step 5) ----
    brief: dict
    markdown: str
    output_dir: str
    assumptions: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
