"""Tavily-backed domain search tools for the research pipeline."""
import asyncio

from tavily import AsyncTavilyClient

import config

RECENCY_DAYS = {"last_7_days": 7, "last_30_days": 30, "last_90_days": 90, "last_12_months": 365}

tavily = AsyncTavilyClient(api_key=config.TAVILY_API_KEY)

MIN_CONTENT_LENGTH = 200  # results shorter than this are title/metadata only -- likely paywalled


async def _tavily_search(query: str, days: int = 30, max_results: int = 5) -> list:
    try:
        response = await tavily.search(
            query=query, max_results=max_results, days=days,
            include_answer=False, include_raw_content=True
        )
        return response.get("results", [])
    except Exception as e:
        print(f"  [Tavily] Search error: {e}")
        return []


def _fmt(results: list) -> list:
    """Formats Tavily results, dropping any where the retrieved content is too short to be useful
    (paywalled, gated, or otherwise inaccessible sources)."""
    formatted = []
    for r in results:
        content = (r.get("raw_content") or r.get("content", ""))[:5000]
        if len(content) < MIN_CONTENT_LENGTH:
            print(f"  [_fmt] Skipped low-content result (likely gated): {r.get('url', '')[:80]}")
            continue
        formatted.append({
            "title": r.get("title"),
            "url": r.get("url"),
            "content": content,
            "score": r.get("score"),
        })
    return formatted


async def search_lisbon_events(date_range: str, event_type: str, specific_events: str = "") -> dict:
    # Runs one targeted search per named event (up to 3).
    if specific_events:
        events = [e.strip() for e in specific_events.split(",")][:3]

        async def _search_one(event: str) -> list:
            return await _tavily_search(f"{event} Lisbon 2026 dates schedule confirmed", days=365, max_results=2)

        results_per_event = await asyncio.gather(*(_search_one(event) for event in events))

        all_results = []
        seen_urls: set = set()
        for results in results_per_event:
            for r in results:
                if r.get("url") not in seen_urls:
                    seen_urls.add(r.get("url"))
                    all_results.append(r)
        query_used = f"targeted: {specific_events} | Lisbon 2026"
        return {
            "status": "success" if all_results else "no_results",
            "query_used": query_used,
            "results": _fmt(all_results),
            "parameters": {"date_range": date_range, "event_type": event_type, "specific_events": specific_events},
        }
    else:
        type_term = "" if event_type == "all" else event_type
        query = f"Lisbon {type_term} {date_range} event hotel demand visitors".strip()
        results = await _tavily_search(query, days=365, max_results=4)
        return {
            "status": "success" if results else "no_results",
            "query_used": query,
            "results": _fmt(results),
            "parameters": {"date_range": date_range, "event_type": event_type},
        }


async def search_hospitality_news(
    query: str, recency: str, preferred_sources: list = None
) -> dict:
    source_hints = {
        "skift": "site:skift.com", "phocuswire": "site:phocuswire.com",
        "hospitalitynet": "site:hospitalitynet.org", "hotel_news_now": "site:hotelnewsnow.com",
        "publituris": "site:publituris.pt", "turismo_de_portugal": "site:turismodeportugal.pt",
        "ine_portugal": "site:ine.pt",
    }
    site_filter = ""
    if preferred_sources and "all" not in preferred_sources:
        hints = [source_hints[s] for s in preferred_sources if s in source_hints]
        site_filter = " OR ".join(hints[:2])
    full_query = f"{query} Lisbon Portugal hotel {site_filter}".strip()
    results = await _tavily_search(full_query, days=RECENCY_DAYS.get(recency, 30), max_results=4)
    return {
        "status": "success" if results else "no_results",
        "query_used": full_query,
        "results": _fmt(results),
        "parameters": {"query": query, "recency": recency, "preferred_sources": preferred_sources},
    }


async def search_str_benchmarks(
    metric: str, time_period: str, hotel_segment: str, additional_terms: str = ""
) -> dict:
    metric_terms = {
        "occupancy": "occupancy rate", "ADR": "average daily rate ADR",
        "RevPAR": "RevPAR revenue per available room",
        "TRevPAR": "TRevPAR total revenue per available room",
        "all": "occupancy ADR RevPAR hotel performance",
    }
    segment_map = {
        "3-star": "3-star budget", "4-star": "4-star upscale",
        "5-star": "5-star luxury", "boutique": "boutique", "all_segments": "",
    }
    base_query = (
        f"Lisbon {segment_map.get(hotel_segment, '')} hotel "
        f"{metric_terms.get(metric, metric)} benchmark {time_period} INE Portugal STR"
    ).strip()
    query = f"{base_query} {additional_terms}".strip() if additional_terms else base_query
    results = await _tavily_search(query, days=365, max_results=4)
    return {
        "status": "success" if results else "no_results",
        "query_used": query,
        "note": "Public benchmark data typically lags current date by 4-8 weeks.",
        "results": _fmt(results),
        "parameters": {
            "metric": metric, "time_period": time_period,
            "hotel_segment": hotel_segment, "additional_terms": additional_terms,
        },
    }


async def search_competitor_intelligence(
    query: str, hotel_segment: str, intelligence_type: str
) -> dict:
    type_term = "" if intelligence_type == "all" else intelligence_type.replace("_", " ")
    full_query = f"Lisbon {hotel_segment} hotel {type_term} {query}".strip()
    results = await _tavily_search(full_query, days=180, max_results=4)
    return {
        "status": "success" if results else "no_results",
        "query_used": full_query,
        "caveats": [
            "Results based on publicly visible signals only.",
            "Point-in-time; pricing may have changed.",
        ],
        "results": _fmt(results),
        "parameters": {"query": query, "hotel_segment": hotel_segment, "intelligence_type": intelligence_type},
    }


TOOL_REGISTRY = {
    "search_lisbon_events": search_lisbon_events,
    "search_hospitality_news": search_hospitality_news,
    "search_str_benchmarks": search_str_benchmarks,
    "search_competitor_intelligence": search_competitor_intelligence,
}


async def execute_tool(tool_name: str, tool_input: dict) -> dict:
    """Runs the named tool with tool_input and returns its result dict, or an error dict if
    tool_name is unknown or the call raises."""
    if tool_name not in TOOL_REGISTRY:
        return {"error": f"Unknown tool: {tool_name}"}
    try:
        return await TOOL_REGISTRY[tool_name](**tool_input)
    except Exception as e:
        return {"error": str(e), "tool": tool_name}
