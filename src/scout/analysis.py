"""Deterministic analytics. The LLM extracts per-posting facts; ALL numbers are computed here
so every figure in the brief traces back to postings."""
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Optional

CURRENCY = {"gb": "GBP", "us": "USD", "in": "INR", "au": "AUD", "ca": "CAD", "nz": "NZD",
            "sg": "SGD", "za": "ZAR", "ch": "CHF", "pl": "PLN", "br": "BRL", "mx": "MXN",
            "de": "EUR", "fr": "EUR", "es": "EUR", "it": "EUR", "nl": "EUR", "be": "EUR", "at": "EUR"}
HOURS_PER_YEAR = 2080
HOURLY_BELOW = 500  # a midpoint under this is treated as an hourly rate and annualised

ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "psql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "ecmascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "power bi": "Power BI", "powerbi": "Power BI", "microsoft power bi": "Power BI",
    "ms excel": "Excel", "microsoft excel": "Excel", "excel": "Excel", "advanced excel": "Excel",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js",
    "mssql": "SQL Server", "ms sql": "SQL Server", "sql server": "SQL Server",
    "microsoft sql server": "SQL Server", "t-sql": "SQL Server", "tsql": "SQL Server",
    "aws": "AWS", "amazon web services": "AWS",
    "gcp": "GCP", "google cloud": "GCP", "google cloud platform": "GCP",
    "azure": "Azure", "microsoft azure": "Azure",
    "python3": "Python", "py": "Python", "golang": "Go",
    "sklearn": "scikit-learn", "scikit learn": "scikit-learn",
    "reactjs": "React", "react.js": "React", "react": "React",
    "mongo": "MongoDB", "mongodb": "MongoDB", "ci/cd": "CI/CD", "cicd": "CI/CD",
}


def skill_key(raw: str) -> str:
    return re.sub(r"[^a-z0-9+#./ -]+", "", raw.lower()).strip()


def canonical_skill(raw: str) -> str:
    k = skill_key(raw)
    if k in ALIASES:
        return ALIASES[k]
    return raw.strip().upper() if len(k) <= 3 else raw.strip()


# ---------- salary ----------
def annualise(smin, smax) -> Optional[tuple[float, bool]]:
    vals = [float(v) for v in (smin, smax) if v]
    if not vals:
        return None
    mid = sum(vals) / len(vals)
    if mid < HOURLY_BELOW:
        return mid * HOURS_PER_YEAR, True
    return mid, False


def pctl(vals: list[float], q: int) -> float:
    return statistics.quantiles(vals, n=4, method="inclusive")[q - 1] if len(vals) > 1 else vals[0]



def salary_stats(relevant: list[dict]) -> dict:
    disclosed = [
        p for p in relevant
        if not p.get("salary_predicted")
        and (p.get("salary_min") or p.get("salary_max"))
    ]

    vals, hourly = [], 0

    for p in disclosed:
        r = annualise(p.get("salary_min"), p.get("salary_max"))
        if r:
            vals.append(r[0])
            hourly += r[1]

    dropped = 0

    if len(vals) >= 5:
        med = statistics.median(vals)
        kept = [v for v in vals if med / 5 <= v <= med * 5]
        dropped = len(vals) - len(kept)
        vals = kept

    n_disclosed = len(vals)


    out = {
        "n_disclosed": n_disclosed,
        "n_dropped_outliers": dropped,
        "n_hourly_converted": hourly,
        "disclosure_rate": (len(disclosed) / len(relevant)) if relevant else 0.0,
        "n_predicted_ignored": sum(
            1 for p in relevant if p.get("salary_predicted")
        )
    }

    if vals:
        med = statistics.median(vals)
        p25, p75 = pctl(vals, 1), pctl(vals, 3)
        out.update(
            median=med,
            p25=p25,
            p75=p75,
            consistency=max(0.0, min(1.0, 1 - (p75 - p25) / med)) if med else 0.0
        )

    return out



# ---------- recency / employers / skills ----------
def _age_days(created: str | None, now: datetime) -> Optional[float]:
    if not created:
        return None
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (now - dt).total_seconds() / 86400)
    except ValueError:
        return None


def recency_stats(relevant: list[dict], now: datetime) -> dict:
    ages = [a for a in (_age_days(p.get("created"), now) for p in relevant) if a is not None]
    if not ages:
        return {"n": 0}
    return {"n": len(ages), "median_age_days": statistics.median(ages),
            "share_7d": sum(a <= 7 for a in ages) / len(ages),
            "share_14d": sum(a <= 14 for a in ages) / len(ages)}


def top_employers(relevant: list[dict], k: int = 5) -> list[tuple[str, int]]:
    c, disp = Counter(), {}
    for p in relevant:
        name = (p.get("company") or "").strip()
        if name:
            key = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
            c[key] += 1; disp.setdefault(key, name)
    return [(disp[k_], n) for k_, n in c.most_common(k)]


def skill_counts(extractions_by_id: dict[str, dict], relevant_ids: list[str]) -> list[tuple[str, int]]:
    """Each posting counts a skill at most once; spelling variants merge via canonical_skill."""
    counts: Counter = Counter()
    for pid in relevant_ids:
        seen = {canonical_skill(s) for s in extractions_by_id[pid].get("skills", []) if s.strip()}
        counts.update(seen)
    return counts.most_common()


# ---------- confidence ----------
def confidence_for(n: int, consistency: float) -> str:
    """High: >=30 postings AND consistency >=0.6. Medium: >=10 AND >=0.3. Else Low.
    `consistency` = share of postings agreeing (skills) or 1-IQR/median (pay); 1.0 for counts."""
    if n >= 30 and consistency >= 0.6:
        return "High"
    if n >= 10 and consistency >= 0.3:
        return "Medium"
    return "Low"


def money(v: float, cur: str) -> str:
    return f"{cur} {v:,.0f}"


# ---------- orchestration ----------
def build_stats(postings: list[dict], extractions: list[dict], country: str,
                now: Optional[datetime] = None) -> dict:
    now = now or datetime.now(timezone.utc)
    ext = {e["id"]: e for e in extractions}                      # last write wins on dup ids
    by_id = {p["id"]: p for p in postings}
    relevant_ids = [i for i, e in ext.items() if e.get("relevant") and i in by_id]
    relevant = [by_id[i] for i in relevant_ids]
    titles = Counter(p["title"].strip().title() for p in relevant)
    sen = Counter(ext[i].get("seniority") or "unknown" for i in relevant_ids)
    return {
        "currency": CURRENCY.get(country, "USD"),
        "n_analysed": len(ext), "n_relevant": len(relevant),
        "employers": top_employers(relevant),
        "n_employers": len({(p.get("company") or "").lower() for p in relevant}),
        "recency": recency_stats(relevant, now),
        "salary": salary_stats(relevant),
        "skills": skill_counts(ext, relevant_ids)[:15],
        "titles": titles.most_common(8),
        "seniority": dict(sen),
    }


def build_facts(stats: dict, api_total: int) -> list[dict]:
    cur, n = stats["currency"], stats["n_relevant"]
    facts = []

    def add(fid, topic, text, nn, conf):
        facts.append({"fact_id": fid, "topic": topic, "text": text, "n": nn, "confidence": conf})

    add("volume", "demand",
        f"{n} relevant postings were analysed; the jobs API reports about {api_total} total matches "
        f"for the search.", n, confidence_for(n, 1.0))
    rc = stats["recency"]
    if rc.get("n"):
        add("recency", "demand",
            f"Median posting age is {rc['median_age_days']:.0f} days; {rc['share_14d']:.0%} were "
            f"posted in the last 14 days.", rc["n"], confidence_for(rc["n"], 1.0))
    if stats["employers"]:
        top = ", ".join(f"{e} ({c})" for e, c in stats["employers"])
        add("employers", "demand",
            f"Top hiring employers: {top}. {stats['n_employers']} distinct employers in the sample.",
            n, confidence_for(n, 1.0))
    s = stats["salary"]
    if s.get("n_disclosed"):
        add("salary", "compensation",
            f"Median annual pay is {money(s['median'], cur)}; middle 50% ranges "
            f"{money(s['p25'], cur)} to {money(s['p75'], cur)}. Based on {s['n_disclosed']} postings "
            f"with employer-stated pay ({s['disclosure_rate']:.0%} of relevant postings disclose pay).",
            s["n_disclosed"], confidence_for(s["n_disclosed"], s["consistency"]))
    else:
        add("salary", "compensation",
            "No relevant postings disclose pay, so no salary range can be given.", 0, "Low")
    for i, (name, cnt) in enumerate(stats["skills"][:8], 1):
        share = cnt / n if n else 0
        add(f"skill_{i}", "skills",
            f"{name} is requested in {share:.0%} of relevant postings ({cnt} of {n}).",
            cnt, confidence_for(n, share))
    return facts
