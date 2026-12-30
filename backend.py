import os
import certifi
from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("LANGSMITH_PROJECT", "AtlasGraph")
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

from datetime import datetime
from typing import Any, TypedDict, Annotated
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import operator
import time
import uuid
import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command, interrupt
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)
from langchain_groq import ChatGroq


from mcp_client import (
    tavily_mcp_search,
    aviation_mcp_call,
    extract_destination,
    extract_destination_with_usage,
    fetch_flights_live,
    forecast_mcp_search,
    weather_mcp_search,
)


def get_database_url():
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError(
            "DATABASE_URL is missing. "
            "Please add your Render PostgreSQL External Database URL to .env"
        )

    if "sslmode=" not in database_url:
        separator = "&" if "?" in database_url else "?"
        database_url = f"{database_url}{separator}sslmode=require"

    return database_url


GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing. Please add it to your .env file.")

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# =========================
# LLM
# =========================
llm = ChatGroq(
    model=GROQ_MODEL,
    api_key=GROQ_API_KEY,
    max_tokens=2560,
)

# =========================
# State - original fields kept, new control fields added
# =========================
class TravelState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str

    # Supervisor + guardrail state
    guardrail_allowed: bool
    guardrail_reason: str
    selected_agents: list[str]
    trip_constraints: dict[str, Any]
    supervisor_reasoning: str

    # Original specialist results
    flight_results: str
    hotel_results: str
    weather_results: str
    itinerary: str

    # New budget + HITL state
    budget_results: str
    approval_request: str
    approved: bool
    human_feedback: str
    final_response: str

    llm_calls: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    latency_s: float
    force_all_agents: bool


# =========================
# Shared helpers
# =========================
KNOWN_AGENTS = {
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "budget_agent",
    "itinerary_agent",
}

AGENT_ORDER = [
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "budget_agent",
    "itinerary_agent",
]


_MODEL_PRICING_PER_M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
}


def _extract_usage(response: Any) -> tuple[int, int]:
    usage = getattr(response, "usage_metadata", None) or {}
    in_tok = usage.get("input_tokens")
    out_tok = usage.get("output_tokens")
    if in_tok is None or out_tok is None:
        tu = (getattr(response, "response_metadata", None) or {}).get("token_usage") or {}
        in_tok = tu.get("prompt_tokens", 0)
        out_tok = tu.get("completion_tokens", 0)
    return int(in_tok or 0), int(out_tok or 0)


def _cost_usd(in_tok: int, out_tok: int) -> float:
    in_rate, out_rate = _MODEL_PRICING_PER_M.get(GROQ_MODEL, (0.0, 0.0))
    return (in_tok / 1_000_000.0) * in_rate + (out_tok / 1_000_000.0) * out_rate


def _add_usage(state: TravelState, in_delta: int, out_delta: int) -> dict[str, Any]:
    in_total = int(state.get("input_tokens", 0)) + int(in_delta)
    out_total = int(state.get("output_tokens", 0)) + int(out_delta)
    return {
        "input_tokens": in_total,
        "output_tokens": out_total,
        "total_tokens": in_total + out_total,
        "estimated_cost_usd": round(_cost_usd(in_total, out_total), 6),
    }


def _llm_invoke(system_prompt: str, user_prompt: str) -> tuple[Any, int, int]:
    response = llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )
    in_tok, out_tok = _extract_usage(response)
    return response, in_tok, out_tok


def _llm_text(system_prompt: str, user_prompt: str) -> str:
    response, _, _ = _llm_invoke(system_prompt, user_prompt)
    return str(response.content)


def _json_from_llm(text: str) -> dict[str, Any]:
    """Extract the first complete JSON object returned by the model."""
    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end < start:
        raise ValueError("The model did not return a JSON object.")

    return json.loads(text[start : end + 1])


def _today_str() -> str:
    return datetime.now().strftime("%B %d, %Y")


def _empty_constraints() -> dict[str, Any]:
    return {
        "destination": "",
        "origin": "",
        "duration": "",
        "budget": "",
        "travel_style": "",
        "special_preferences": [],
    }


# =========================
# Supervisor Agent + Input Guardrail (Single Combined LLM Call)
# =========================
def supervisor_agent(state: TravelState):
    query = state["user_query"]
    llm_calls = state.get("llm_calls", 0)
    today = _today_str()

    system_prompt = (
        f"Today's date is {today}. You are both the input guardrail and "
        "multi-agent supervisor for AtlasGraph, a travel-planning application. "
        "Return strict JSON only with no markdown fences or extra text."
    )

    combined_prompt = f"""
Step 1 (Guardrail): Determine whether the user request belongs to travel planning
or travel information. Valid requests include destinations, flights, hotels, weather,
budgets, visas, transportation, sightseeing, food, packing, or itineraries.
Block clearly unrelated requests (coding, math, homework, essays, recipes, general QA)
and requests asking for harmful or illegal instructions. Do not block a valid travel
request merely because some details are missing.

Step 2 (Routing & Constraints - only if allowed is true):
Choose only the specialist agents needed for the request:
- flight_agent: flights, airports, airlines, routes, airfare, or booking advice
- hotel_agent: hotels, accommodation, neighborhoods, or places to stay
- weather_agent: weather, climate, season, forecast, or packing advice
- budget_agent: cost, affordability, price limits, or budget feasibility
- itinerary_agent: creates the integrated travel plan and must always be included

If allowed is false, set selected_agents to [] and leave trip_constraints empty.

Return strict JSON only using this exact schema:
{{
  "allowed": true,
  "reason": "",
  "selected_agents": ["flight_agent", "hotel_agent", "weather_agent", "budget_agent", "itinerary_agent"],
  "trip_constraints": {{
    "destination": "",
    "origin": "",
    "duration": "",
    "budget": "",
    "travel_style": "",
    "special_preferences": []
  }},
  "supervisor_reasoning": ""
}}

User request:
{query}
"""

    default_block_reason = (
        "AtlasGraph can only help with travel-planning requests. "
        "Please ask about a destination, flight, hotel, weather, budget, "
        "or itinerary."
    )

    in_tok = 0
    out_tok = 0
    try:
        resp, in_tok, out_tok = _llm_invoke(system_prompt, combined_prompt)
        raw = str(resp.content)
        llm_calls += 1
        parsed = _json_from_llm(raw)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("allowed"), bool):
            raise ValueError("Guardrail 'allowed' boolean is missing or ambiguous.")
        allowed = parsed["allowed"]
        guardrail_reason = str(parsed.get("reason", "")).strip()
    except Exception as exc:
        print(f"Supervisor/guardrail error: {exc}")
        err_text = f"{type(exc).__name__}: {exc}".lower()
        # Let upstream rate-limit / service errors bubble up to FastAPI's sanitized handler.
        if any(
            tok in err_text
            for tok in ("429", "413", "401", "403", "404", "rate_limit", "rate limit", "timeout", "timed out")
        ):
            raise
        reason = (
            "AtlasGraph could not safely validate this request. "
            "Please rephrase your travel-planning question."
        )
        return {
            "guardrail_allowed": False,
            "guardrail_reason": reason,
            "selected_agents": [],
            "trip_constraints": _empty_constraints(),
            "supervisor_reasoning": reason,
            "final_response": reason,
            "messages": [AIMessage(content=f"Guardrail blocked request: {reason}")],
            "llm_calls": llm_calls,
            **_add_usage(state, in_tok, out_tok),
        }

    # Short-circuit immediately before reading selected_agents when blocked.
    if not allowed:
        reason = guardrail_reason or default_block_reason
        return {
            "guardrail_allowed": False,
            "guardrail_reason": reason,
            "selected_agents": [],
            "trip_constraints": _empty_constraints(),
            "supervisor_reasoning": reason,
            "final_response": reason,
            "messages": [AIMessage(content=f"Guardrail blocked request: {reason}")],
            "llm_calls": llm_calls,
            **_add_usage(state, in_tok, out_tok),
        }

    if state.get("force_all_agents", False):
        selected_agents = AGENT_ORDER.copy()
    else:
        requested_agents = parsed.get("selected_agents", [])
        if not isinstance(requested_agents, list):
            requested_agents = []
        selected_agents = [
            name for name in AGENT_ORDER
            if name in requested_agents and name in KNOWN_AGENTS
        ]

        # The itinerary agent integrates whichever specialist results were selected.
        if "itinerary_agent" not in selected_agents:
            selected_agents.append("itinerary_agent")

    constraints = _empty_constraints()
    parsed_constraints = parsed.get("trip_constraints", {})
    if isinstance(parsed_constraints, dict):
        constraints.update(parsed_constraints)

    reasoning = str(
        parsed.get("supervisor_reasoning") or parsed.get("reasoning") or ""
    ).strip()

    return {
        "guardrail_allowed": True,
        "guardrail_reason": guardrail_reason,
        "selected_agents": selected_agents,
        "trip_constraints": constraints,
        "supervisor_reasoning": reasoning,
        "messages": [AIMessage(content="Supervisor created the agent plan.")],
        "llm_calls": llm_calls,
        **_add_usage(state, in_tok, out_tok),
    }


# =========================
# Guardrail blocked response
# =========================
def guardrail_blocked_agent(state: TravelState):
    reason = state.get("final_response") or state.get("guardrail_reason") or (
        "This request was blocked by the travel input guardrail."
    )
    return {
        "final_response": reason,
        "messages": [AIMessage(content=reason)],
    }


# =========================
# Flight Agent - original behavior kept
# =========================
FLIGHT_AGENT_PROMPT = """
You are a travel flight expert.

User Query:
{query}

Trip Constraints:
{constraints}

Airport & Live Flight Data (local airportsdata + AviationStack /v1/flights):
{flight_api_data}

Generate concise travel guidance:
1. Departure airport (use exact IATA/name from data above when available)
2. Arrival airport (use exact IATA/name from data above when available)
3. Airlines / live scheduled flights from the data above (note clearly if no exact pair row was active)
4. Typical flight duration
5. Estimated airfare range (clearly label as approximate estimate; live ticket prices are not provided by the API)
6. Peak season pricing warning & booking advice
"""


def _run_flight_task(state: TravelState) -> dict[str, Any]:
    query = state["user_query"]
    constraints = state.get("trip_constraints") or {}
    origin = str(constraints.get("origin") or os.getenv("DEFAULT_ORIGIN_IATA", "DEL")).strip()
    destination = str(constraints.get("destination") or query).strip()

    in_tok = 0
    out_tok = 0
    calls_delta = 0
    try:
        flight_api = fetch_flights_live(origin=origin, destination=destination, limit=5)
        prompt = FLIGHT_AGENT_PROMPT.format(
            query=query,
            constraints=constraints,
            flight_api_data=json.dumps(flight_api, ensure_ascii=False)[:2800],
        )
        response, in_tok, out_tok = _llm_invoke(
            f"Today's date is {_today_str()}. You are an expert travel flight planner.",
            prompt,
        )
        calls_delta = 1
        flight_data = str(response.content)
    except Exception as exc:
        print(f"FLIGHT AGENT ERROR: {type(exc).__name__}: {exc}", flush=True)
        flight_data = (
            "Live flight information is temporarily unavailable. "
            "Provide general route and airline guidance labeled as non-live advice."
        )

    return {
        "flight_results": flight_data,
        "message": AIMessage(content="Flight recommendations generated"),
        "llm_calls_delta": calls_delta,
        "in_tok": in_tok,
        "out_tok": out_tok,
    }


def flight_agent(state: TravelState):
    out = _run_flight_task(state)
    return {
        "flight_results": out["flight_results"],
        "messages": [out["message"]],
        "llm_calls": state.get("llm_calls", 0) + out["llm_calls_delta"],
        **_add_usage(state, out["in_tok"], out["out_tok"]),
    }


# =========================
# Hotel Agent - Tavily MCP (0 LLM calls)
# =========================
def _run_hotel_task(state: TravelState) -> dict[str, Any]:
    query = f"Best hotels for {state['user_query']}"
    try:
        hotel_results = asyncio.run(tavily_mcp_search(query))
    except Exception as exc:
        print(
            f"HOTEL AGENT MCP ERROR: {type(exc).__name__}: {exc}",
            flush=True,
        )
        hotel_results = (
            "Live hotel search is temporarily unavailable. "
            "Provide general accommodation and neighborhood "
            "guidance based on the destination and clearly "
            "label it as non-live advice."
        )
    return {
        "hotel_results": hotel_results,
        "message": AIMessage(content="Hotel information processed."),
        "llm_calls_delta": 0,
        "in_tok": 0,
        "out_tok": 0,
    }


def hotel_agent(state: TravelState):
    out = _run_hotel_task(state)
    return {
        "hotel_results": out["hotel_results"],
        "messages": [out["message"]],
    }


# =========================
# Weather Agent - Custom FastMCP server
# =========================
def _run_weather_task(state: TravelState) -> dict[str, Any]:
    constraints = state.get("trip_constraints") or {}
    city = str(constraints.get("destination") or "").strip()
    in_tok = 0
    out_tok = 0
    calls_delta = 0

    if not city:
        city, in_tok, out_tok = extract_destination_with_usage(state["user_query"])
        calls_delta = 1

    try:
        weather_data = asyncio.run(weather_mcp_search(city))
        forecast_data = asyncio.run(forecast_mcp_search(city))
        weather_results = f"""
Current Weather:
{weather_data}

Forecast:
{forecast_data}
"""
    except Exception as exc:
        print(
            f"WEATHER AGENT MCP ERROR: {type(exc).__name__}: {exc}",
            flush=True,
        )
        weather_results = (
            f"Live weather information for {city} "
            "is temporarily unavailable. Give general "
            "seasonal guidance and advise the traveler "
            "to verify the forecast before departure."
        )

    return {
        "weather_results": weather_results,
        "message": AIMessage(content="Weather information processed."),
        "llm_calls_delta": calls_delta,
        "in_tok": in_tok,
        "out_tok": out_tok,
    }


def weather_agent(state: TravelState):
    out = _run_weather_task(state)
    return {
        "weather_results": out["weather_results"],
        "messages": [out["message"]],
        "llm_calls": state.get("llm_calls", 0) + out["llm_calls_delta"],
        **_add_usage(state, out["in_tok"], out["out_tok"]),
    }


# =========================
# Budget Agent - new specialist
# =========================
def _truncate(value: Any, limit: int) -> str:
    """Keep specialist payloads compact so prompts stay within free-tier TPM limits."""
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[:limit] + "... [truncated]"


def budget_agent(state: TravelState):
    prompt = f"""
Analyze whether this trip is realistic for the user's budget.

User Query:
{state['user_query']}

Trip Constraints:
{state.get('trip_constraints', {})}

Flight Results:
{_truncate(state.get('flight_results', ''), 2000)}

Hotel Results:
{_truncate(state.get('hotel_results', ''), 3000)}

Weather Results:
{_truncate(state.get('weather_results', ''), 1200)}

Return:
1. Estimated cost categories
2. Budget risk areas
3. Money-saving suggestions
4. Overall feasibility

If exact live prices are unavailable, clearly label estimates as approximate.
"""

    response, in_tok, out_tok = _llm_invoke(
        (
            f"Today's date is {_today_str()}. You are a practical travel budget analyst. "
            "Ground cost analysis in the provided MCP tool outputs; clearly label any "
            "unavailable live prices as approximate estimates."
        ),
        prompt,
    )

    return {
        "budget_results": response.content,
        "messages": [AIMessage(content="Budget assessment generated.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
        **_add_usage(state, in_tok, out_tok),
    }


# =========================
# Itinerary Agent - original behavior extended with selected results
# =========================
def itinerary_agent(state: TravelState):
    prompt = f"""
Create a complete travel itinerary.

User Query:
{state['user_query']}

Trip Constraints:
{state.get('trip_constraints', {})}

Flight Results:
{_truncate(state.get('flight_results', ''), 2000)}

Hotel Results:
{_truncate(state.get('hotel_results', ''), 3000)}

Weather Results:
{_truncate(state.get('weather_results', ''), 1200)}

Budget Results:
{_truncate(state.get('budget_results', ''), 2000)}

Make the itinerary practical, concise, and ready for human review (and usable directly if approved as-is).
Formatting & Grounding Rules:
- Keep each day concise with 3-4 compact rows or bullets per day so the plan never gets truncated.
- Never put line breaks or bullet lists inside Markdown table cells; separate items with semicolons (;).
- Ground flight, hotel, and weather sections in the provided MCP tool outputs above.
- When live prices or data are unavailable, clearly label figures as approximate estimates.
- Only include sections relevant to the requested specialists (omit empty/unrequested ones).
"""

    response, in_tok, out_tok = _llm_invoke(
        (
            f"Today's date is {_today_str()}. You are an expert travel planner. "
            "Produce clean, compact Markdown with intact tables (no line breaks or bullets inside table cells)."
        ),
        prompt,
    )

    approval_request = (
        "Please review the generated draft itinerary. Approve it to create the "
        "final polished plan, or provide feedback for revision."
    )

    return {
        "itinerary": response.content,
        "approval_request": approval_request,
        "messages": [AIMessage(content="Draft itinerary created for human review.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
        **_add_usage(state, in_tok, out_tok),
    }


# =========================
# Human-in-the-Loop approval
# =========================
def human_approval_agent(state: TravelState):
    # Do not wrap interrupt() in try/except. LangGraph uses it to pause execution.
    review = interrupt(
        {
            "question": "Do you approve this itinerary?",
            "draft_itinerary": state.get("itinerary", ""),
            "approval_request": state.get("approval_request", ""),
            "selected_agents": state.get("selected_agents", []),
            "supervisor_reasoning": state.get("supervisor_reasoning", ""),
            "expected_response": {
                "approved": True,
                "feedback": "Optional revision feedback",
            },
        }
    )

    approved = bool(review.get("approved", False))
    human_feedback = str(review.get("feedback", "")).strip()

    return {
        "approved": approved,
        "human_feedback": human_feedback,
        "messages": [AIMessage(content="Human approval step completed.")],
    }


# =========================
# Final Response Agent - original format kept, HITL feedback added
# =========================
def final_agent(state: TravelState):
    approved = bool(state.get("approved", False))
    feedback = (state.get("human_feedback") or "").strip()

    # Skip redundant LLM call when user directly approves the draft with no revision feedback.
    if approved and not feedback:
        itinerary = state.get("itinerary", "")
        return {
            "final_response": itinerary,
            "messages": [AIMessage(content=itinerary)],
        }

    review_instruction = f"""
The user requested a revision. Apply this feedback carefully:
{feedback or 'Improve the draft before finalizing it.'}
"""

    final_prompt = f"""
Generate the final revised travel response for the user.

Human Review:
{review_instruction}

User Request:
{state['user_query']}

Supervisor Constraints:
{state.get('trip_constraints', {})}

Flights:
{_truncate(state.get('flight_results', ''), 2000)}

Hotels:
{_truncate(state.get('hotel_results', ''), 3000)}

Weather:
{_truncate(state.get('weather_results', ''), 1200)}

Budget Analysis:
{_truncate(state.get('budget_results', ''), 2000)}

Draft Itinerary:
{_truncate(state.get('itinerary', ''), 3500)}

Format the final answer cleanly using relevant sections (Trip Summary, Flight Information, Hotel Suggestions, Weather Information, Day-by-Day Itinerary, Estimated Budget, Final Recommendations).

Important:
- Keep each day concise (3-4 compact rows or bullets per day) so the output never gets truncated.
- Never put line breaks or bullet lists inside Markdown table cells; separate items with semicolons (;).
- Ground flight, hotel, and weather sections in the fetched MCP tool outputs above.
- Clearly label unavailable live ticket/hotel prices as approximate estimates.
- Include weather-based travel advice when weather data was requested.
- Incorporate the human revision feedback carefully.
"""

    response, in_tok, out_tok = _llm_invoke(
        (
            f"Today's date is {_today_str()}. You are a professional AI travel booking assistant. "
            "Produce clean, compact Markdown with intact tables (no line breaks or bullets inside table cells)."
        ),
        final_prompt,
    )

    return {
        "final_response": response.content,
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1,
        **_add_usage(state, in_tok, out_tok),
    }


# =========================
# Dynamic Supervisor Routing
# =========================
# =========================
# Dynamic Supervisor Routing + Parallel Fan-Out / Fan-In
# =========================
PARALLEL_SPECIALISTS = ("flight_agent", "hotel_agent", "weather_agent")


def parallel_specialists_node(state: TravelState):
    """Run selected independent specialists (flight/hotel/weather) concurrently."""
    selected = _selected_agents(state)
    to_run = [name for name in PARALLEL_SPECIALISTS if name in selected]
    if not to_run:
        return {}

    runners = {
        "flight_agent": _run_flight_task,
        "hotel_agent": _run_hotel_task,
        "weather_agent": _run_weather_task,
    }

    if len(to_run) == 1:
        results_by_name = {to_run[0]: runners[to_run[0]](state)}
    else:
        with ThreadPoolExecutor(max_workers=len(to_run)) as pool:
            future_map = {pool.submit(runners[name], state): name for name in to_run}
            results_by_name = {
                name: future.result() for future, name in future_map.items()
            }

    updates: dict[str, Any] = {}
    messages: list[AnyMessage] = []
    calls_delta = 0
    in_delta = 0
    out_delta = 0

    for name in to_run:
        out = results_by_name[name]
        if name == "flight_agent":
            updates["flight_results"] = out["flight_results"]
        elif name == "hotel_agent":
            updates["hotel_results"] = out["hotel_results"]
        elif name == "weather_agent":
            updates["weather_results"] = out["weather_results"]
        messages.append(out["message"])
        calls_delta += out["llm_calls_delta"]
        in_delta += out["in_tok"]
        out_delta += out["out_tok"]

    updates["messages"] = messages
    updates["llm_calls"] = state.get("llm_calls", 0) + calls_delta
    updates.update(_add_usage(state, in_delta, out_delta))
    return updates


ROUTE_MAP = {
    "guardrail_blocked": "guardrail_blocked",
    "parallel_specialists": "parallel_specialists",
    "budget_agent": "budget_agent",
    "itinerary_agent": "itinerary_agent",
}


def _selected_agents(state: TravelState) -> list[str]:
    selected = state.get("selected_agents", [])
    return [agent for agent in AGENT_ORDER if agent in selected]


def route_from_supervisor(state: TravelState) -> str:
    if not state.get("guardrail_allowed", True):
        return "guardrail_blocked"

    selected = _selected_agents(state)
    if any(name in selected for name in PARALLEL_SPECIALISTS):
        return "parallel_specialists"
    if "budget_agent" in selected:
        return "budget_agent"
    return "itinerary_agent"


def route_after_parallel(state: TravelState) -> str:
    selected = _selected_agents(state)
    return "budget_agent" if "budget_agent" in selected else "itinerary_agent"


def route_after_agent(current_agent: str):
    def route(state: TravelState) -> str:
        selected = _selected_agents(state)
        current_index = AGENT_ORDER.index(current_agent)

        for next_agent in AGENT_ORDER[current_index + 1 :]:
            if next_agent in selected:
                return next_agent

        return "itinerary_agent"

    return route


# =========================
# Build Graph
# =========================
graph = StateGraph(TravelState)

graph.add_node("supervisor", supervisor_agent)
graph.add_node("guardrail_blocked", guardrail_blocked_agent)
graph.add_node("parallel_specialists", parallel_specialists_node)
graph.add_node("budget_agent", budget_agent)
graph.add_node("itinerary_agent", itinerary_agent)
graph.add_node("human_approval", human_approval_agent)
graph.add_node("final_agent", final_agent)

graph.add_edge(START, "supervisor")
graph.add_conditional_edges("supervisor", route_from_supervisor, ROUTE_MAP)
graph.add_conditional_edges(
    "parallel_specialists",
    route_after_parallel,
    {"budget_agent": "budget_agent", "itinerary_agent": "itinerary_agent"},
)
graph.add_conditional_edges(
    "budget_agent",
    route_after_agent("budget_agent"),
    {"itinerary_agent": "itinerary_agent"},
)

graph.add_edge("itinerary_agent", "human_approval")
graph.add_edge("human_approval", "final_agent")
graph.add_edge("final_agent", END)
graph.add_edge("guardrail_blocked", END)

# =========================
# PostgreSQL Checkpointer - resilient connection pool for Neon/Render
# =========================
DATABASE_URL = get_database_url()
_pool = ConnectionPool(
    conninfo=DATABASE_URL,
    min_size=1,
    max_size=5,
    max_idle=120,
    reconnect_timeout=30,
    check=ConnectionPool.check_connection,
    open=True,
    kwargs={
        "autocommit": True,
        "row_factory": dict_row,
        "prepare_threshold": 0,
        "keepalives": 1,
        "keepalives_idle": 30,
        "keepalives_interval": 10,
        "keepalives_count": 3,
    },
)
checkpointer = PostgresSaver(_pool)
checkpointer.setup()

travel_graph = graph.compile(checkpointer=checkpointer)


# =========================
# FastAPI-facing helpers
# =========================
def _interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__", [])
    if not interrupts:
        return None

    first_interrupt = interrupts[0]
    payload = getattr(first_interrupt, "value", first_interrupt)
    return payload if isinstance(payload, dict) else {"value": payload}


def _serialize_result(
    result: dict[str, Any],
    thread_id: str,
) -> dict[str, Any]:
    messages = result.get("messages", [])
    last_message = messages[-1].content if messages else ""
    answer = result.get("final_response") or last_message
    interrupt_payload = _interrupt_payload(result)

    if interrupt_payload:
        answer = interrupt_payload.get("draft_itinerary") or result.get(
            "itinerary", ""
        )

    return {
        "thread_id": thread_id,
        "answer": answer,
        "requires_approval": interrupt_payload is not None,
        "approval_request": (
            interrupt_payload.get("approval_request", "")
            if interrupt_payload
            else result.get("approval_request", "")
        ),
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "weather_results": result.get("weather_results", ""),
        "budget_results": result.get("budget_results", ""),
        "itinerary": (
            interrupt_payload.get("draft_itinerary", "")
            if interrupt_payload
            else result.get("itinerary", "")
        ),
        "selected_agents": result.get("selected_agents", []),
        "trip_constraints": result.get("trip_constraints", {}),
        "supervisor_reasoning": result.get("supervisor_reasoning", ""),
        "guardrail_allowed": result.get("guardrail_allowed", True),
        "guardrail_reason": result.get("guardrail_reason", ""),
        "approved": result.get("approved"),
        "human_feedback": result.get("human_feedback", ""),
        "llm_calls": result.get("llm_calls", 0),
        "input_tokens": result.get("input_tokens", 0),
        "output_tokens": result.get("output_tokens", 0),
        "total_tokens": result.get("total_tokens", 0),
        "estimated_cost_usd": result.get("estimated_cost_usd", 0.0),
        "latency_s": round(float(result.get("latency_s", 0.0)), 2),
    }


def run_travel_agent(
    user_input: str,
    thread_id: str | None = None,
    force_all_agents: bool = False,
):
    """Start a new travel-planning run and pause at human approval."""
    if not thread_id:
        thread_id = f"user_{uuid.uuid4().hex}"

    config = {"configurable": {"thread_id": thread_id}}
    t0 = time.perf_counter()

    result = travel_graph.invoke(
        {
            "messages": [HumanMessage(content=user_input)],
            "user_query": user_input,
            "guardrail_allowed": True,
            "guardrail_reason": "",
            "selected_agents": [],
            "trip_constraints": _empty_constraints(),
            "supervisor_reasoning": "",
            "flight_results": "",
            "hotel_results": "",
            "weather_results": "",
            "budget_results": "",
            "itinerary": "",
            "approval_request": "",
            "approved": False,
            "human_feedback": "",
            "final_response": "",
            "llm_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
            "latency_s": 0.0,
            "force_all_agents": force_all_agents,
        },
        config=config,
    )
    result["latency_s"] = time.perf_counter() - t0
    return _serialize_result(result, thread_id)


def resume_travel_agent(
    thread_id: str,
    approved: bool,
    feedback: str = "",
):
    """Resume the paused LangGraph thread after human review."""
    if not thread_id:
        raise ValueError("thread_id is required to resume a travel plan.")

    config = {"configurable": {"thread_id": thread_id}}
    t0 = time.perf_counter()
    result = travel_graph.invoke(
        Command(
            resume={
                "approved": approved,
                "feedback": feedback.strip(),
            }
        ),
        config=config,
    )
    result["latency_s"] = time.perf_counter() - t0
    return _serialize_result(result, thread_id)
