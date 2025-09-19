import os
import json
import time
from typing import Any, Dict, List, Optional

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# =========================
# Environment & Clients
# =========================
load_dotenv()

APIFY_TOKEN = os.getenv("APIFY_TOKEN", "").strip()
APIFY_ACTOR = os.getenv("APIFY_ACTOR", "dev_fusion~linkedin-profile-scraper").strip()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
try:
    from openai import OpenAI  # type: ignore
    openai_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None
except Exception:
    openai_client = None  # OpenAI is optional

APIFY_API = "https://api.apify.com/v2"

# =========================
# FastAPI App
# =========================
app = FastAPI(title="Competitor Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # lock down in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# Request Models
# =========================
class AnalyseRequest(BaseModel):
    competitorUrl: str
    # By default we return EVERYTHING (raw + normalized + report + summary)
    summaryOnly: Optional[bool] = False
    includeRaw: Optional[bool] = True
    requireOpenAI: Optional[bool] = False
    # Extra inputs your actor may need (proxy/session cookie, etc.)
    # Example: {"proxyConfiguration":{"useApifyProxy":true}, "sessionCookie":"li_at=XXXX"}
    actorInput: Optional[Dict[str, Any]] = None

# =========================
# Helpers
# =========================
def _get_json_safe(r: requests.Response) -> Any:
    try:
        return r.json()
    except Exception:
        return {"_text": r.text}

def _coalesce(*vals):
    for v in vals:
        if isinstance(v, str):
            s = v.strip()
            if s:
                return s
        elif v not in (None, "", [], {}):
            return v
    return None

def _get_name(v) -> Optional[str]:
    if isinstance(v, str):
        return v.strip() or None
    if isinstance(v, dict):
        for k in ("name", "companyName", "schoolName", "organization", "title"):
            s = v.get(k)
            if isinstance(s, str) and s.strip():
                return s.strip()
    return None

def _ensure_list(v):
    if v is None:
        return []
    if isinstance(v, list):
        return v
    return [v]

def _dedup_str_list(items: List[str]) -> List[str]:
    out, seen = [], set()
    for s in items:
        k = s.lower()
        if k not in seen:
            seen.add(k)
            out.append(s)
    return out

def _extract_skills(p: Dict[str, Any]) -> List[str]:
    pools = []
    for k in ("skills", "skillsV2", "topSkills", "skill"):
        if p.get(k):
            pools.extend(_ensure_list(p[k]))
    skills: List[str] = []
    for it in pools:
        if isinstance(it, str):
            s = it.strip()
            if s:
                skills.append(s)
        elif isinstance(it, dict):
            s = _coalesce(it.get("name"), it.get("skill"), it.get("title"))
            if s:
                skills.append(s)
    return _dedup_str_list(skills)

def _extract_interests(p: Dict[str, Any]) -> List[str]:
    pools = []
    for k in ("interests", "interestsV2", "following", "interestedIn"):
        if p.get(k):
            pools.extend(_ensure_list(p[k]))
    out: List[str] = []
    for it in pools:
        if isinstance(it, str):
            s = it.strip()
            if s:
                out.append(s)
        elif isinstance(it, dict):
            s = _coalesce(it.get("name"), it.get("title"))
            if s:
                out.append(s)
    return _dedup_str_list(out)

def _format_experiences(exps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for e in exps or []:
        title = _coalesce(e.get("title"), e.get("position"), _get_name(e.get("title")))
        company = _coalesce(e.get("companyName"), _get_name(e.get("company")), _get_name(e.get("organization")))
        desc = _coalesce(e.get("description"), e.get("summary"))
        start = _coalesce(e.get("startDate"), e.get("from"), e.get("dateFrom"), e.get("start"))
        end = _coalesce(e.get("endDate"), e.get("to"), e.get("dateTo"), e.get("end"))
        current = e.get("isCurrent") if "isCurrent" in e else e.get("current")

        item = {k: v for k, v in {
            "title": title,
            "companyName": company,
            "startDate": start,
            "endDate": end,
            "current": bool(current) if current is not None else None,
            "location": _coalesce(e.get("locationName"), e.get("location")),
            "employmentType": e.get("employmentType"),
            "description": desc,
        }.items() if v not in (None, "", [], {})}

        if item:
            out.append(item)
    return out

def _format_educations(eds: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for e in eds or []:
        school = _coalesce(e.get("schoolName"), _get_name(e.get("school")), _get_name(e.get("organization")))
        degree = _coalesce(e.get("degreeName"), e.get("degree"))
        field = _coalesce(e.get("fieldOfStudy"), e.get("field"))
        start = _coalesce(e.get("startDate"), e.get("from"), e.get("dateFrom"), e.get("start"))
        end = _coalesce(e.get("endDate"), e.get("to"), e.get("dateTo"), e.get("end"))

        item = {k: v for k, v in {
            "school": school,
            "degree": degree,
            "fieldOfStudy": field,
            "startDate": start,
            "endDate": end,
            "grade": e.get("grade") if isinstance(e.get("grade"), str) else None,
        }.items() if v not in (None, "", [], {})}

        if item:
            out.append(item)
    return out

def _apify_start_run(actor_id: str, token: str, payload: Dict[str, Any]) -> str:
    url = f"{APIFY_API}/acts/{actor_id}/runs"
    try:
        r = requests.post(
            url,
            params={"token": token, "waitForFinish": 0},
            json=payload,
            timeout=(10, 20),
            headers={"Accept": "application/json", "Content-Type": "application/json",
                     "User-Agent": "competitor-backend/2.2"},
        )
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Apify start failed: {e}")
    if r.status_code not in (200, 201):
        raise HTTPException(status_code=502, detail=f"Apify start failed: {r.text[:800]}")
    data = (r.json() or {}).get("data") or {}
    run_id = data.get("id")
    if not run_id:
        raise HTTPException(status_code=502, detail=f"Apify start returned no run id: {r.text[:800]}")
    return run_id

def _apify_poll_run(run_id: str, token: str, timeout_secs: int = 600) -> str:
    url = f"{APIFY_API}/actor-runs/{run_id}"
    deadline = time.time() + timeout_secs
    interval = 3.0
    while time.time() < deadline:
        try:
            r = requests.get(url, params={"token": token}, timeout=(10, 10))
        except requests.RequestException as e:
            raise HTTPException(status_code=502, detail=f"Apify poll failed: {e}")
        if r.status_code != 200:
            raise HTTPException(status_code=502, detail=f"Apify poll failed: {r.text[:800]}")
        data = (r.json() or {}).get("data") or {}
        status = data.get("status")
        if status == "SUCCEEDED":
            ds = data.get("defaultDatasetId")
            if not ds:
                raise HTTPException(status_code=502, detail="Apify run succeeded but no dataset id.")
            return ds
        if status in ("FAILED", "TIMED-OUT", "ABORTED"):
            raise HTTPException(status_code=502, detail=f"Apify run {status}: {json.dumps(data)[:800]}")
        time.sleep(interval)
        interval = min(interval * 1.5, 20.0)
    raise HTTPException(status_code=504, detail="Apify run did not finish within timeout.")

def _apify_fetch_items(dataset_id: str, token: str) -> Any:
    url = f"{APIFY_API}/datasets/{dataset_id}/items"
    try:
        r = requests.get(
            url,
            params={"token": token, "clean": "true"},
            timeout=(10, 60),
            headers={"Accept": "application/json", "User-Agent": "competitor-backend/2.2"},
        )
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Apify dataset fetch failed: {e}")
    if r.status_code != 200:
        raise HTTPException(status_code=502, detail=f"Apify dataset fetch failed: {r.text[:800]}")
    return _get_json_safe(r)

def normalize_profile(p: Dict[str, Any]) -> Dict[str, Any]:
    full_name = _coalesce(
        p.get("fullName"),
        " ".join([x for x in [p.get("firstName", ""), p.get("lastName", "")] if x]).strip()
    )
    exp_list = _coalesce(p.get("experiences"), p.get("experience"), p.get("positions")) or []
    edu_list = _coalesce(p.get("educations"), p.get("education")) or []
    return {
        "fullName": full_name or None,
        "headline": p.get("headline"),
        "companyName": p.get("companyName"),
        "companyIndustry": p.get("companyIndustry"),
        "locationName": _coalesce(p.get("locationName"), p.get("addressWithCountry")),
        "connections": p.get("connections"),
        "profileUrl": _coalesce(p.get("linkedinUrl"), p.get("profileUrl")),
        "experiences": exp_list,
        "educations": edu_list,
        "skills": _extract_skills(p),
        "interests": _extract_interests(p),
        "profilePic": _coalesce(p.get("profilePic"), p.get("profilePicHighQuality")),
    }

def build_summary(profile: Dict[str, Any]) -> str:
    # Simple safe summary; swap to OpenAI below if desired.
    fallback = (
        f"{profile.get('fullName') or 'This person'} works at "
        f"{profile.get('companyName') or 'an unspecified company'}"
        + (f" ({profile.get('companyIndustry')})." if profile.get("companyIndustry") else ".")
    )
    if not openai_client:
        return fallback
    try:
        prompt = (
            "Write a concise 2–3 sentence summary of this LinkedIn profile for a competitor report.\n\n"
            f"Name: {profile.get('fullName')}\n"
            f"Headline: {profile.get('headline')}\n"
            f"Company: {profile.get('companyName')}\n"
            f"Industry: {profile.get('companyIndustry')}\n"
            f"Location: {profile.get('locationName')}\n"
            f"Connections: {profile.get('connections')}\n"
        )
        resp = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=150,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception:
        return fallback

def render_report_md(apify_item: Dict[str, Any]) -> str:
    """Build an Apify-like Markdown report from the raw item."""
    n = normalize_profile(apify_item)
    exps = _format_experiences(n.get("experiences") or [])
    edus = _format_educations(n.get("educations") or [])
    skills = n.get("skills") or []
    interests = n.get("interests") or []

    lines = []
    lines.append(f"# {n.get('fullName') or 'LinkedIn Profile'}")
    if n.get("headline"):
        lines.append(f"**Headline:** {n['headline']}")
    if n.get("profileUrl"):
        lines.append(f"**Profile:** {n['profileUrl']}")
    if n.get("locationName"):
        lines.append(f"**Location:** {n['locationName']}")
    if n.get("connections"):
        lines.append(f"**Connections:** {n['connections']}")
    if n.get("companyName"):
        comp = n['companyName']
        if n.get("companyIndustry"):
            comp += f" ({n['companyIndustry']})"
        lines.append(f"**Company:** {comp}")

    # Experience
    lines.append("\n## Experience")
    if exps:
        for e in exps:
            title = _coalesce(e.get("title"), "Role")
            company = f" — {e['companyName']}" if e.get("companyName") else ""
            dates = ""
            if e.get("startDate") or e.get("endDate"):
                dates = f" ({_coalesce(e.get('startDate'), '?')} – {_coalesce(e.get('endDate'), 'Present')})"
            lines.append(f"- **{title}**{company}{dates}")
            if e.get("location"):
                lines.append(f"  - Location: {e['location']}")
            if e.get("employmentType"):
                lines.append(f"  - Type: {e['employmentType']}")
            if e.get("description"):
                lines.append(f"  - {e['description']}")
    else:
        lines.append("- (no public experience listed)")

    # Education
    lines.append("\n## Education")
    if edus:
        for e in edus:
            school = e.get("school") or "School"
            deg = f", {e['degree']}" if e.get("degree") else ""
            field = f" — {e['fieldOfStudy']}" if e.get("fieldOfStudy") else ""
            dates = ""
            if e.get("startDate") or e.get("endDate"):
                dates = f" ({_coalesce(e.get('startDate'), '?')} – {_coalesce(e.get('endDate'), 'Present')})"
            lines.append(f"- **{school}**{deg}{field}{dates}")
            if e.get("grade"):
                lines.append(f"  - Grade: {e['grade']}")
    else:
        lines.append("- (no public education listed)")

    # Skills
    lines.append("\n## Skills")
    if skills:
        lines.append(", ".join(skills))
    else:
        lines.append("(no public skills listed)")

    # Interests
    lines.append("\n## Interests")
    if interests:
        lines.append(", ".join(interests))
    else:
        lines.append("(no public interests listed)")

    return "\n".join(lines)

# =========================
# Routes
# =========================
@app.get("/")
def root() -> Dict[str, Any]:
    return {"message": "FastAPI backend is running!"}

@app.get("/health")
def health() -> Dict[str, Any]:
    return {"ok": True, "apify_actor": APIFY_ACTOR or None, "openai": bool(openai_client)}

@app.post("/analyse")
def analyse(req: AnalyseRequest) -> Dict[str, Any]:
    if not APIFY_TOKEN:
        raise HTTPException(status_code=500, detail="APIFY_TOKEN is not set in environment")

    url = (req.competitorUrl or "").strip()
    if not url:
        raise HTTPException(status_code=400, detail="competitorUrl is required")

    # 1) Start Apify run (pass through extra inputs like proxy/session cookie)
    actor_input: Dict[str, Any] = {"profileUrls": [url]}
    if isinstance(req.actorInput, dict) and req.actorInput:
        actor_input.update(req.actorInput)
    run_id = _apify_start_run(APIFY_ACTOR, APIFY_TOKEN, actor_input)

    # 2) Poll until finished
    dataset_id = _apify_poll_run(run_id, APIFY_TOKEN, timeout_secs=600)

    # 3) Fetch ALL items
    items = _apify_fetch_items(dataset_id, APIFY_TOKEN)
    if isinstance(items, dict) and "error" in items:
        raise HTTPException(status_code=502, detail=f"Apify error: {json.dumps(items)[:1000]}")
    if not isinstance(items, list) or not items:
        raise HTTPException(status_code=502, detail=f"Unexpected Apify format: {json.dumps(items)[:1000]}")

    # Use the first item (actors usually return one per profile URL)
    raw = items[0]
    normalized = normalize_profile(raw)

    # 4) Summary + Apify-like Markdown report
    if req.requireOpenAI and not openai_client:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY not set; requireOpenAI=true")
    summary = build_summary(normalized)
    md_report = render_report_md(raw)

    # 5) Respond
    if req.summaryOnly:
        resp: Dict[str, Any] = {"report": summary}
        if req.includeRaw:
            resp["apifyRaw"] = items
        return resp

    payload: Dict[str, Any] = {
        "summary": summary,          # short sentence/AI summary
        "report": md_report,         # Apify-like Markdown report
        "rawData": [normalized],     # convenience normalized view
    }
    if req.includeRaw:
        payload["apifyRaw"] = items  # ALL fields from actor
    return payload
