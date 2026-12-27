from pathlib import Path
import traceback

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from backend import run_travel_agent, resume_travel_agent

# This is kept from the original project to allow the existing synchronous
# agent functions to call async MCP helpers inside FastAPI.
import nest_asyncio

nest_asyncio.apply()

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="AtlasGraph",
    description=(
        "AtlasGraph — Stateful Multi-Agent Travel Orchestrator with LangGraph, "
        "MCP, Supervisor, Guardrails, Human-in-the-Loop, and FastAPI Frontend"
    ),
    version="2.0.0",
)

app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static",
)

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


class TravelRequest(BaseModel):
    message: str
    thread_id: str | None = None


class ApprovalRequest(BaseModel):
    thread_id: str = Field(min_length=1)
    approved: bool
    feedback: str = ""


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


def _public_error_message(exc: Exception) -> tuple[int, str]:
    """Map internal exceptions to safe, non-revealing messages for the frontend."""
    text = f"{type(exc).__name__}: {exc}".lower()

    if any(tok in text for tok in ("429", "rate_limit", "rate limit", "too many requests", "quota")):
        return (
            429,
            "The AI service is temporarily busy or has reached its usage limit. "
            "Please wait a bit and try again.",
        )

    if any(tok in text for tok in ("413", "request too large")):
        return (
            413,
            "This request was too large for the AI service to process. "
            "Please try a shorter or more focused prompt.",
        )

    if any(tok in text for tok in ("psycopg", "connection is closed", "operationalerror", "connectionpool", "pool")):
        return (
            503,
            "The planning service is temporarily reconnecting to storage. "
            "Please try again in a moment.",
        )

    if any(tok in text for tok in ("timeout", "timed out")):
        return (
            504,
            "The request timed out. Please try a shorter prompt or retry shortly.",
        )

    if any(tok in text for tok in ("401", "403", "404", "invalid api key", "model_not_found")):
        return (
            502,
            "The AI service is temporarily unavailable. Please try again later.",
        )

    return (
        500,
        "Something went wrong while processing your travel request. "
        "Please try again.",
    )


@app.post("/api/travel")
async def travel_planner(request_data: TravelRequest):
    try:
        user_message = request_data.message.strip()

        if not user_message:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Message cannot be empty.",
                },
            )

        result = run_travel_agent(
            user_input=user_message,
            thread_id=request_data.thread_id,
        )

        return JSONResponse(
            content={
                "success": True,
                **result,
            }
        )

    except Exception as exc:
        print("ERROR:", exc)
        traceback.print_exc()
        status_code, public_message = _public_error_message(exc)

        return JSONResponse(
            status_code=status_code,
            content={
                "success": False,
                "error": public_message,
            },
        )


@app.post("/api/travel/approve")
async def approve_travel_plan(request_data: ApprovalRequest):
    try:
        if not request_data.approved and not request_data.feedback.strip():
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Please provide revision feedback when rejecting the draft.",
                },
            )

        result = resume_travel_agent(
            thread_id=request_data.thread_id,
            approved=request_data.approved,
            feedback=request_data.feedback,
        )

        return JSONResponse(
            content={
                "success": True,
                **result,
            }
        )

    except Exception as exc:
        print("APPROVAL ERROR:", exc)
        traceback.print_exc()
        status_code, public_message = _public_error_message(exc)

        return JSONResponse(
            status_code=status_code,
            content={
                "success": False,
                "error": public_message,
            },
        )


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "message": "AtlasGraph API is running",
        "features": [
            "supervisor_agent",
            "input_guardrail",
            "human_in_the_loop",
        ],
    }


@app.get("/favicon.ico")
async def favicon():
    return JSONResponse(content={})


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )
