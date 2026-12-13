"""The jobs API as a LangChain tool. The model decides what/where/how many pages to query.

Design: the tool returns a SHORT text summary to the model (cheap on tokens) and the full
postings as an *artifact* (response_format="content_and_artifact") that the graph keeps."""
import os
import re
import time
from typing import Any

import requests
from . import config
from langchain_core.tools import tool
from pydantic import BaseModel, Field

ADZUNA_COUNTRIES = {"at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "gb", "in",
                    "it", "mx", "nl", "nz", "pl", "sg", "us", "za"}
BASE = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
PAGE_SIZE = 50


class AuthError(RuntimeError):
    pass


def _fetch_page(country: str, page: int, params: dict, timeout: int = 15, max_attempts: int = 4) -> dict:
    """One HTTP call with retry + exponential backoff on timeouts, 429 and 5xx."""
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        raise AuthError("ADZUNA_APP_ID / ADZUNA_APP_KEY are not set")
    url = BASE.format(country=country, page=page)
    q = {**params, "app_id": app_id, "app_key": app_key, "results_per_page": PAGE_SIZE,
         "content-type": "application/json"}
    last = "unknown error"
    for attempt in range(max_attempts):
        try:
            r = requests.get(url, params=q, timeout=timeout)
        except (requests.Timeout, requests.ConnectionError) as e:
            last = f"network error: {e.__class__.__name__}"
            time.sleep(min(2 ** attempt, 8))
            continue
        if r.status_code in (401, 403):
            raise AuthError(f"Adzuna rejected the credentials (HTTP {r.status_code})")
        if r.status_code == 429 or r.status_code >= 500:
            last = f"HTTP {r.status_code} (rate limit / server)"
            wait = r.headers.get("Retry-After")
            time.sleep(min(float(wait) if wait and wait.isdigit() else 2 ** attempt * 1.5, 20))
            continue
        if r.status_code >= 400:
            raise ValueError(f"HTTP {r.status_code}: {r.text[:160]}")
        return r.json()
    raise RuntimeError(f"gave up after {max_attempts} attempts: {last}")


def _clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text or "")).strip()


def _normalise(r: dict, query: str) -> dict:
    return {
        "id": str(r.get("id")),
        "title": _clean(r.get("title")),
        "company": _clean((r.get("company") or {}).get("display_name")),
        "location": _clean((r.get("location") or {}).get("display_name")),
        "created": r.get("created"),
        "salary_min": r.get("salary_min"),
        "salary_max": r.get("salary_max"),
        # Adzuna *estimates* salaries for many ads. Those are not employer-disclosed pay.
        "salary_predicted": str(r.get("salary_is_predicted", "0")) == "1",
        "description": _clean(r.get("description")),  # NOTE: API returns a truncated snippet
        "contract_time": r.get("contract_time"),
        "url": r.get("redirect_url"),
        "query": query,
    }


def run_search(what: str, where: str, country: str, max_days_old: int = 30,
               pages: int = 2) -> tuple[str, dict[str, Any]]:
    """Core logic (also called directly as a fallback). Never raises: returns an error artifact."""
    country = country.lower()
    postings, total, error, kind = [], 0, None, None
    if country not in ADZUNA_COUNTRIES:
        error, kind = f"country '{country}' is not supported by Adzuna", "bad_input"
    else:
        for page in range(1, max(1, min(pages, config.MAX_PAGES)) + 1):
            try:
                data = _fetch_page(country, page, {"what": what, "where": where,
                                                   "max_days_old": max_days_old})
            except AuthError as e:
                error, kind = str(e), "auth"
                break
            except Exception as e:
                error, kind = str(e), "error"
                break
            total = data.get("count", 0)
            results = data.get("results", [])
            postings += [_normalise(x, what) for x in results]
            if len(results) < PAGE_SIZE:
                break
    artifact = {"postings": postings, "total": total, "error": error, "error_kind": kind,
                "query": {"what": what, "where": where, "country": country}}
    if error:
        summary = f"ERROR for what='{what}' where='{where}': {error}. Fetched {len(postings)} before failing."
    else:
        summary = (f"what='{what}' where='{where}' country={country}: API reports {total} matches; "
                   f"fetched {len(postings)} postings. Sample titles: "
                   + "; ".join(p["title"] for p in postings[:5]))
    return summary, artifact


class SearchJobsInput(BaseModel):
    what: str = Field(description="Job title / keywords, e.g. 'data analyst'.")
    where: str = Field(description="City, state or region, e.g. 'Bangalore' or 'Texas'.")
    country: str = Field(description="Lowercase ISO-2 country code supported by Adzuna, e.g. 'in'.")
    max_days_old: int = Field(default=30, description="Only postings newer than this many days.")
    pages: int = Field(default=2, ge=1, le=4, description="Pages of 50 results to fetch (1-4).")


@tool(args_schema=SearchJobsInput, response_format="content_and_artifact")
def search_jobs(what: str, where: str, country: str, max_days_old: int = 30, pages: int = 2):
    """Search live job postings on Adzuna. Call once per job-title variant. Returns a short
    summary; the full postings are captured by the agent. If it reports an ERROR, adjust
    the arguments (e.g. a simpler 'where') or stop."""
    return run_search(what, where, country, max_days_old, pages)
