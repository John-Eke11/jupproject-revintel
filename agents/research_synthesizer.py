"""Synthesis, report generation, and source-grounding helpers. generate_report is free-text
(not structured output). The grounding/merge helpers operate on plain dicts -- ResearchAgentState's
synthesis/best_synthesis fields are typed as `dict`; research_graph.py converts a ResearchSynthesis
to a dict via model_dump() before these helpers see it."""
import hashlib
import re
from typing import Literal, Optional
from urllib.parse import urlparse

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

import config
from agents.identity import JUPITER_IDENTITY
from errors import CLAUDE_ERRORS
from llm import date_context, free_text_call, structured_call

SYNTHESIZER_SYSTEM = f"""{JUPITER_IDENTITY}

Synthesise the provided web research findings into a structured intelligence report.

Rules:
1. Every factual claim must cite its source URL exactly as it appears in the research digest.
2. Include the result_id tag from the research digest in each finding — copy it exactly as shown.
3. Distinguish confirmed facts (sourced), forecasts (uncertainty noted), and historical patterns (past != future).
4. Grade confidence explicitly and tie it to source quality — never hedge vaguely:
   - High confidence: consistent signal across multiple recent, credible sources — state it directly.
   - Medium confidence: mixed recency or source quality — flag it once, specifically.
   - Low confidence: single source, old data, or conflicting signals — state it and note verification needed.
5. Signal the evidentiary basis at the start of each finding — e.g. "Three sources from the past 30 days indicate..."
   not "It appears that possibly..."
6. Include a LIMITATIONS section — written in plain language for a revenue manager.
   - Do NOT include result_id values, internal tags, or technical identifiers in limitations text.
   - Limitations should describe data gaps, geographic scope, recency, or access issues in plain terms.
   - Only include a limitation if it would change how the revenue manager acts on the finding.
   - Be concise — one sentence per limitation.

Confidence: high = official body within 30 days | medium = tier-1 trade press or official >30 days | low = blog/undated/official >90 days"""

_REPORT_SYSTEM = """You are a hospitality revenue intelligence analyst for the Lisbon hotel market.
Write a structured one-page research report addressed DIRECTLY to the revenue manager who asked
the question — they ARE the reader. Base it solely on the numbered findings provided.

## Report structure

Choose sections based on what the findings actually cover. Only include a section if findings support it.
Do not force sections the data cannot fill.

Possible sections (adapt titles to the content):
- **Executive Summary** — always present. 2-3 sentences. The single most important insight, with [n] citation.
- **Demand Drivers & Events** — confirmed events with dates, expected attendance, and demand impact.
- **Market Performance & Benchmarks** — occupancy, ADR, RevPAR data with period and segment context.
- **Competitive Landscape** — competitor rate positioning, new supply, or strategic moves.
- **Market Trends** — tourism forecasts, airline capacity changes, macro factors.
- **Revenue Implications** — always present. 3 concise, specific, actionable bullets the reader can act on immediately.

## Formatting rules
- Use ## for section headings (rendered as markdown).
- Address the reader directly as "you"/"your" — they are the revenue manager. Never refer to
  "the revenue manager" or "your revenue manager" in the third person.
- Write in plain language — no academic hedging, no passive voice.
- Be specific: use actual numbers, dates, event names, and segment labels from the findings.
- Cite every factual claim with [n] immediately after the claim.
- Do not write a Sources section — sources are displayed separately.
- Do not write a "What we couldn't verify" / limitations section or sub-heading of any kind —
  unresolved gaps and limitations are displayed separately in their own section. Do not
  duplicate them here.
- Do not refer to yourself or narrate what you are doing. Just write the report.
- Target length: 400-600 words. Sections should be as long as the findings warrant — not padded, not truncated.
- If fewer than 3 findings are available, write what you can honestly support — do not call out
  the gap explicitly, it is handled elsewhere."""

NO_DATA_RESPONSE = {
    "findings": [],
    "gm_summary": (
        "The web search did not return sufficient verifiable data to answer this question confidently. "
        "This may be because the information is paywalled, not yet published, or outside the search index. "
        "The revenue manager should consult INE Portugal, Turismo de Lisboa, or STR directly."
    ),
    "limitations": [
        "No verifiable data found in web research for this specific query.",
        "Recommend checking INE Portugal (ine.pt), Turismo de Lisboa, or STR for primary market data.",
        "Tavily search results may not cover paywalled trade publications or real-time OTA data.",
    ],
}


class ResearchFinding(BaseModel):
    result_id: str = Field(description="The result_id tag from the research digest, copied exactly as shown.")
    claim: str = Field(description="The finding in plain language — evidentiary basis first, then the finding.")
    source: str = Field(description="URL from the research digest, exactly as it appears.")
    relevance: str = Field(description="Why this matters for the question.")
    confidence: Literal["high", "medium", "low"]


class ResearchSynthesis(BaseModel):
    reasoning: str = Field(
        description="New field, purely additive -- work through each finding's source recency/quality "
        "before assigning its confidence grade. Nothing downstream reads this; it exists so the "
        "confidence-grading judgment is inspectable, matching every other structured decision in "
        "this codebase."
    )
    findings: list[ResearchFinding]
    limitations: list[str] = Field(
        default_factory=list,
        description="Plain-language limitations for a revenue manager -- no result_id values or "
        "technical identifiers, only data gaps/scope/recency/access issues that would change how "
        "they act on a finding.",
    )


async def synthesize_research(question: str, digest: str) -> Optional[ResearchSynthesis]:
    """Returns None on a parse/API failure; caller falls back to best_synthesis."""
    user_content = f"## Question\n{question}\n\n## Web Research\n{digest}"

    try:
        return await structured_call(
            SYNTHESIZER_SYSTEM, [HumanMessage(content=user_content)],
            config.RESEARCH_MODEL, ResearchSynthesis, dynamic_suffix=date_context(),
        )
    except CLAUDE_ERRORS as exc:
        print(f"  [Synthesizer] failed: {exc}")
        return None


async def generate_report(question: str, findings: list[dict], gaps: Optional[list[str]] = None) -> str:
    """Findings are numbered for inline [n] citations; the order matches the sources array in the
    answer SSE event ([1] -> sources[0], etc). gaps are critic-identified aspects the research
    couldn't answer, used to steer the model away from overstating confidence."""
    numbered = "\n".join(
        f"[{i + 1}] {f.get('claim', '')} | Source: {f.get('source', '')} | Confidence: {f.get('confidence', '')}"
        for i, f in enumerate(findings)
    )
    gaps_section = ""
    if gaps:
        gaps_section = (
            "\n\nFor your awareness only — these gaps are shown to the reader in a separate "
            "section, do NOT restate or reference them in the report itself. Use them only to "
            "avoid overstating confidence in related areas:\n"
            + "\n".join(f"- {g}" for g in gaps)
        )
    try:
        return await free_text_call(
            _REPORT_SYSTEM, [HumanMessage(content=f"Question: {question}\n\nFindings:\n{numbered}{gaps_section}")],
            config.RESEARCH_MODEL, dynamic_suffix=date_context(),
        )
    except CLAUDE_ERRORS as exc:
        print(f"  [Report] API error: {exc}")
        return "Report unavailable — please review the findings directly."


# ── Trust/grounding helpers (pure, operate on plain dicts) ───────────────────


def _extract_url(text: str) -> str:
    match = re.search(r'https?://[^\s\)\]"]+', text)
    return match.group(0) if match else ""


def _domain(url: str) -> str:
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return ""


def _ground_findings(findings: list[dict], research_results: list) -> tuple[list[dict], list[str]]:
    """Returns (grounded_findings, grounding_notes): findings whose source URL domain appears in
    research_results, plus a note on how many were dropped."""
    result_domains: set = set()
    for r in research_results:
        for wr in r.get("result", {}).get("results", []):
            d = _domain(wr.get("url", ""))
            if d:
                result_domains.add(d)

    if not result_domains:
        return findings, []

    grounded = []
    removed = 0
    for finding in findings:
        url = _extract_url(finding.get("source", ""))
        if url and _domain(url) in result_domains:
            grounded.append(finding)
        else:
            removed += 1
            print(f"  [Source Grounding] Removed — unverifiable source: {finding.get('source', '')[:60]}")

    if removed == 0:
        return findings, []

    return grounded, [f"{removed} finding(s) removed — source URL could not be verified against retrieved web content."]


def _clean_limitations(limitations: list, max_items: int = 10) -> list:
    """Strips result_id references from limitation strings and caps the list to the first
    max_items entries."""
    cleaned = []
    for lim in limitations:
        # Remove patterns like "(result_id: abc123ef)" or "result_id: abc123ef"
        lim = re.sub(r'\(?\bresult_id[s]?:\s*[a-f0-9, ]+\)?', '', lim, flags=re.IGNORECASE)
        lim = lim.strip().strip(',').strip()
        if lim:
            cleaned.append(lim)
    return cleaned[:max_items]


def _result_id(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()[:8] if url else ""


def _merge_findings(best: dict, new_findings: list) -> dict:
    existing_ids = {f.get("result_id") for f in best.get("findings", [])}
    to_add = [f for f in new_findings if f.get("result_id") not in existing_ids]
    merged = dict(best)
    merged["findings"] = best.get("findings", []) + to_add
    return merged
