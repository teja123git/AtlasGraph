import os
import shutil
import sys
from pathlib import Path
from typing import Any

import airportsdata
import certifi
import requests
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient


# =========================================================
# Environment setup
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# Support both environment-variable names.
AVIATION_STACK_API_KEY = (
    os.getenv("AVIATION_STACK_API_KEY")
    or os.getenv("AVIATIONSTACK_API_KEY")
)

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

WEATHER_SERVER_PATH = Path(os.path.abspath(BASE_DIR / "custom_weather_mcp_server.py"))
UVX_COMMAND = shutil.which("uvx") or "uvx"


def _require_env(name: str, value: str | None) -> str:
    """Return an environment value or raise a readable setup error."""

    if not value:
        raise RuntimeError(
            f"{name} is missing. "
            f"Add {name}=your_key to the project .env file."
        )

    return value


def _subprocess_env(**updates: str | None) -> dict[str, str]:
    """
    Preserve the current environment (Linux, Windows, or Docker) and add MCP API keys.
    """

    env = os.environ.copy()

    for key, value in updates.items():
        if value:
            env[key] = value

    return env


# =========================================================
# LLM
# =========================================================

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

llm = ChatGroq(
    model=GROQ_MODEL,
    api_key=_require_env("GROQ_API_KEY", GROQ_API_KEY),
)


# =========================================================
# MCP client
# =========================================================

client = MultiServerMCPClient(
    {
        "tavily": {
            "transport": "streamable_http",
            "url": (
                "https://mcp.tavily.com/mcp/"
                f"?tavilyApiKey={TAVILY_API_KEY or ''}"
            ),
        },

        "aviationstack": {
            "transport": "stdio",
            "command": UVX_COMMAND,
            "args": [
                "aviationstack-mcp",
            ],
            "env": _subprocess_env(
                AVIATION_STACK_API_KEY=AVIATION_STACK_API_KEY,
            ),
        },

        "weather": {
            "transport": "stdio",

            # Uses the active Python interpreter for cross-platform portability (Linux/Windows/Docker).
            "command": sys.executable,

            # Uses the resolved absolute path to the custom weather MCP server.
            "args": [
                str(WEATHER_SERVER_PATH),
            ],

            "env": _subprocess_env(
                OPENWEATHER_API_KEY=OPENWEATHER_API_KEY,
            ),
        },
    }
)


async def _get_server_tool(
    server_name: str,
    tool_name: str,
):
    """
    Load one tool from one MCP server.

    This prevents a broken weather or AviationStack server from
    crashing an unrelated Tavily request.
    """

    if server_name == "tavily":
        _require_env(
            "TAVILY_API_KEY",
            TAVILY_API_KEY,
        )

    elif server_name == "aviationstack":
        _require_env(
            "AVIATION_STACK_API_KEY",
            AVIATION_STACK_API_KEY,
        )

        if shutil.which("uvx") is None:
            raise RuntimeError(
                "uvx was not found. Install uv, reopen the terminal, "
                "activate the travel environment, and run "
                "`uvx --version`."
            )

    elif server_name == "weather":
        _require_env(
            "OPENWEATHER_API_KEY",
            OPENWEATHER_API_KEY,
        )

        if not WEATHER_SERVER_PATH.is_file():
            raise FileNotFoundError(
                f"Weather MCP server not found: "
                f"{WEATHER_SERVER_PATH}"
            )

    # Important: load only the requested MCP server.
    tools = await client.get_tools(
        server_name=server_name,
    )

    tool = next(
        (
            item
            for item in tools
            if item.name == tool_name
        ),
        None,
    )

    if tool is None:
        available_tools = (
            ", ".join(
                sorted(item.name for item in tools)
            )
            or "none"
        )

        raise RuntimeError(
            f"MCP tool '{tool_name}' was not found "
            f"on server '{server_name}'. "
            f"Available tools: {available_tools}"
        )

    return tool


# =========================================================
# MCP connection test
# =========================================================

async def get_all_tools() -> None:
    """
    Test every MCP server independently.

    One failed server will not stop the remaining tests.
    """

    for server_name in (
        "tavily",
        "aviationstack",
        "weather",
    ):
        try:
            tools = await client.get_tools(
                server_name=server_name,
            )

            tool_names = (
                ", ".join(
                    tool.name
                    for tool in tools
                )
                or "no tools"
            )

            print(
                f"{server_name}: OK -> {tool_names}"
            )

        except Exception as exc:
            print(
                f"{server_name}: FAILED -> "
                f"{type(exc).__name__}: {exc}"
            )


# =========================================================
# Tavily MCP
# =========================================================

async def tavily_mcp_search(query: str):
    search_tool = await _get_server_tool(
        "tavily",
        "tavily_search",
    )

    return await search_tool.ainvoke(
        {
            "query": query,
        }
    )


# =========================================================
# AviationStack MCP
# =========================================================

async def aviation_mcp_call(
    tool_name: str,
    tool_args: dict[str, Any] | None = None,
):
    aviation_tool = await _get_server_tool(
        "aviationstack",
        tool_name,
    )

    return await aviation_tool.ainvoke(
        tool_args or {}
    )


# =========================================================
# Weather MCP
# =========================================================

async def weather_mcp_search(city: str):
    weather_tool = await _get_server_tool(
        "weather",
        "get_current_weather",
    )

    return await weather_tool.ainvoke(
        {
            "city": city,
        }
    )


async def forecast_mcp_search(city: str):
    forecast_tool = await _get_server_tool(
        "weather",
        "get_forecast",
    )

    return await forecast_tool.ainvoke(
        {
            "city": city,
        }
    )


# =========================================================
# Destination extractor
# =========================================================

def extract_destination(query: str) -> str:
    destination, _, _ = extract_destination_with_usage(query)
    return destination


def extract_destination_with_usage(query: str) -> tuple[str, int, int]:
    prompt = f"""
Extract only the destination city or country from the travel request.

Travel request:
{query}

Return only the destination name.
Do not add any explanation.
"""

    response = llm.invoke(prompt)
    destination = str(response.content).strip()
    if not destination:
        raise ValueError("The destination could not be extracted.")

    usage = getattr(response, "usage_metadata", None) or {}
    in_tok = usage.get("input_tokens")
    out_tok = usage.get("output_tokens")
    if in_tok is None or out_tok is None:
        tu = (getattr(response, "response_metadata", None) or {}).get("token_usage") or {}
        in_tok = tu.get("prompt_tokens", 0)
        out_tok = tu.get("completion_tokens", 0)

    return destination, int(in_tok or 0), int(out_tok or 0)


# =========================================================
# Local IATA Airport Lookup + Live AviationStack /v1/flights
# =========================================================

_AIRPORTS_IATA: dict[str, dict[str, Any]] | None = None

_CITY_IATA_HINTS = {
    "delhi": "DEL",
    "new delhi": "DEL",
    "mumbai": "BOM",
    "bangalore": "BLR",
    "bengaluru": "BLR",
    "chennai": "MAA",
    "hyderabad": "HYD",
    "kolkata": "CCU",
    "tokyo": "HND",
    "japan": "HND",
    "osaka": "KIX",
    "kyoto": "KIX",
    "dubai": "DXB",
    "abu dhabi": "AUH",
    "bangkok": "BKK",
    "thailand": "BKK",
    "phuket": "HKT",
    "singapore": "SIN",
    "bali": "DPS",
    "denpasar": "DPS",
    "indonesia": "DPS",
    "london": "LHR",
    "paris": "CDG",
    "france": "CDG",
    "rome": "FCO",
    "italy": "FCO",
    "amsterdam": "AMS",
    "lisbon": "LIS",
    "zurich": "ZRH",
    "seoul": "ICN",
    "new york": "JFK",
    "nyc": "JFK",
    "toronto": "YYZ",
    "sydney": "SYD",
    "dhaka": "DAC",
}


def _get_airports() -> dict[str, dict[str, Any]]:
    global _AIRPORTS_IATA
    if _AIRPORTS_IATA is None:
        _AIRPORTS_IATA = airportsdata.load("IATA")
    return _AIRPORTS_IATA


def find_airport_iata(place: str) -> dict[str, Any] | None:
    """Resolve a city, country, or IATA code to airport metadata in <5ms locally."""
    text = (place or "").strip()
    if not text:
        return None

    airports = _get_airports()
    upper = text.upper()
    if len(upper) == 3 and upper in airports:
        return airports[upper]

    lower = text.lower()
    for key, code in _CITY_IATA_HINTS.items():
        if key in lower and code in airports:
            return airports[code]

    # Exact city match first, then substring match preferring major "International" airports.
    exact = [
        info for info in airports.values()
        if str(info.get("city", "")).lower() == lower
    ]
    candidates = exact or [
        info for info in airports.values()
        if lower in str(info.get("city", "")).lower()
        or lower in str(info.get("name", "")).lower()
    ]
    if not candidates:
        return None

    candidates.sort(
        key=lambda a: (0 if "international" in str(a.get("name", "")).lower() else 1, len(str(a.get("name", ""))))
    )
    return candidates[0]


def fetch_flights_live(
    origin: str,
    destination: str,
    limit: int = 5,
) -> dict[str, Any]:
    """Combine local IATA lookup with AviationStack free-tier /v1/flights."""
    origin_info = find_airport_iata(origin) or find_airport_iata(os.getenv("DEFAULT_ORIGIN_IATA", "DEL"))
    dest_info = find_airport_iata(destination)

    result: dict[str, Any] = {
        "origin_airport": {
            "iata": origin_info["iata"],
            "name": origin_info["name"],
            "city": origin_info["city"],
            "country": origin_info["country"],
        } if origin_info else None,
        "destination_airport": {
            "iata": dest_info["iata"],
            "name": dest_info["name"],
            "city": dest_info["city"],
            "country": dest_info["country"],
        } if dest_info else None,
        "live_flights": [],
        "live_api_status": "skipped",
    }

    if not AVIATION_STACK_API_KEY:
        result["live_api_status"] = "missing_api_key"
        return result

    params: dict[str, Any] = {
        "access_key": AVIATION_STACK_API_KEY,
        "limit": limit,
    }
    if origin_info and dest_info:
        params["dep_iata"] = origin_info["iata"]
        params["arr_iata"] = dest_info["iata"]

    try:
        resp = requests.get(
            "https://api.aviationstack.com/v1/flights",
            params=params,
            timeout=12,
        )
        resp.raise_for_status()
        payload = resp.json()
        raw_flights = payload.get("data") or []
        if not raw_flights and origin_info and dest_info:
            # Retry with destination arrivals only if exact pair has no current active row.
            params.pop("dep_iata", None)
            resp2 = requests.get(
                "https://api.aviationstack.com/v1/flights",
                params=params,
                timeout=12,
            )
            if resp2.ok:
                raw_flights = resp2.json().get("data") or []

        for item in raw_flights[:limit]:
            dep = item.get("departure") or {}
            arr = item.get("arrival") or {}
            airline = item.get("airline") or {}
            flight = item.get("flight") or {}
            result["live_flights"].append(
                {
                    "airline": airline.get("name"),
                    "flight_iata": flight.get("iata"),
                    "status": item.get("flight_status"),
                    "dep_iata": dep.get("iata"),
                    "dep_scheduled": dep.get("scheduled"),
                    "arr_iata": arr.get("iata"),
                    "arr_scheduled": arr.get("scheduled"),
                }
            )
        result["live_api_status"] = "ok"
    except Exception as exc:
        result["live_api_status"] = f"error: {type(exc).__name__}"

    return result