"""Pydantic models: LLM-facing schemas (structured output) and the final brief."""
from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill", "Not assessed"]

# ---------- Step 2: request assessment ----------
class ClarityAssessment(BaseModel):
    is_clear: bool = Field(description="True if role and location are specific enough to search.")
    questions: list[str] = Field(default_factory=list,
                                 description="1-3 targeted questions; empty if clear.")
    role: str = Field(description="Best-guess normalised job role, e.g. 'Data Analyst'.")
    location: str = Field(description="Best-guess normalised location, e.g. 'Bengaluru'.")
    country_code: str = Field(description="Lowercase ISO-2 country code, e.g. 'in', 'us', 'gb'.")
    seniority: Optional[str] = None
    remote_preference: Optional[str] = None
    currency: Optional[str] = None
    assumptions: list[str] = Field(default_factory=list,
                                   description="Interpretations you made without asking.")

    @field_validator("questions")
    @classmethod
    def _cap(cls, v):  # never show more than 3 questions
        return [q for q in v if q.strip()][:3]


# ---------- Step 3: search plan ----------
class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="1-5 job-title variants to search.")
    location: str
    country_code: str
    max_days_old: int = Field(default=30, ge=1, le=365)
    target_postings: int = Field(default=200, ge=20, le=600)
    rationale: str = Field(description="One sentence on why this plan.")


# ---------- Step 4: per-posting extraction ----------
class PostingExtraction(BaseModel):
    id: str
    relevant: bool = Field(description="Is this posting genuinely for the target role?")
    skills: list[str] = Field(default_factory=list,
                              description="Concrete skills/tools/certs named in the posting.")
    seniority: Optional[Literal["intern", "junior", "mid", "senior", "lead", "unknown"]] = "unknown"


class BatchExtraction(BaseModel):
    items: list[PostingExtraction]


# ---------- Step 5: brief ----------
class DraftInsight(BaseModel):
    fact_id: str = Field(description="id of the fact this insight is based on.")
    statement: str = Field(description="Plain-English finding. Use only numbers from the fact.")


class BriefDraft(BaseModel):
    """What the LLM writes. Numbers, confidence tags and run notes are added by code."""
    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[DraftInsight]
    suggested_title: str
    lead_skills: list[str] = Field(description="3-6 skills, chosen ONLY from the provided list.")
    outlook: Outlook
    outlook_reason: str = Field(description="One line, citing a fact.")


class Insight(BaseModel):
    fact_id: str
    statement: str
    confidence: Confidence
    postings_behind: int


class SalaryBand(BaseModel):
    low: float
    high: float
    median: float
    currency: str
    period: str = "year"
    basis: str


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: Optional[SalaryBand] = None
    top_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str


class RunNotes(BaseModel):
    questions_and_answers: list[dict]
    api_total_matches: int
    postings_fetched: int
    postings_analysed: int
    postings_relevant: int
    postings_with_disclosed_pay: int
    search_broadenings: int
    assumptions: list[str]
    warnings: list[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_at: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
