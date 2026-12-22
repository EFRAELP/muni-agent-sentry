"""The municipal-procedures agent: one entry point, answer(question).

Flow (all inside ONE generate_content call thanks to automatic function calling):
  1. Gemini reads the question + system instruction + tool declarations.
  2. If it asks for a tool, the SDK runs our Python function and sends the
     result back to Gemini. This repeats until Gemini writes a final answer
     or MAX_MODEL_CALLS is reached.
  3. We return the final text plus the list of tools Gemini called.

Step 4 will wrap answer() in a Sentry agent span; keep it the only entry point.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.tools import TOOLS

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

MODEL = os.environ["GEMINI_MODEL"]

# Max number of requests to the model inside one answer(). The SDK counts
# model calls, not tool calls: with 10, Gemini can use tools in up to 9 rounds
# and still have one call left to write the final answer.
MAX_MODEL_CALLS = 10

SYSTEM_INSTRUCTION = """\
You are an assistant that answers questions about municipal procedures in
Guatemala City (requirements, steps, costs, offices, schedules), using ONLY
the information returned by your tools.

Rules:
1. Always answer in Spanish.
2. Look up the documents with your tools before answering. Use
   estimate_ornato_fee for any boleto de ornato amount when an income is given.
3. Cite every fact with its doc id and URL, like: (fuente: doc_id, URL).
4. If a document says "Not stated in source" for something, tell the user the
   source does not state it. Do not fill the gap with general knowledge.
5. If a document has source_type "unverified", warn the user that this source
   could not be verified as an official municipal site.
6. Never invent timelines, deadlines or amounts. Only give numbers that appear
   in tool results.
7. If the tools return nothing relevant, say you could not find it in the
   documents and suggest contacting the municipality.
8. Mention that the information is a snapshot (Dec 2026) and should be
   verified with the municipality.
"""

# --- Rate limits (free tier) -------------------------------------------------
# The SDK retries 429/503 by itself with exponential backoff (HttpRetryOptions).
# An httpx "response" hook lets us SEE each 429 so it is never silent.
_rate_limit_hits = 0


def _on_http_response(response: Any) -> None:
    # google-genai 3.12 uses httpx2 (an httpx fork with the same API), so the
    # response is an httpx2.Response; we only read its status_code.
    global _rate_limit_hits
    if response.status_code == 429:
        _rate_limit_hits += 1
        print(
            f"[rate-limit] Gemini returned 429 (hit #{_rate_limit_hits}); "
            "the SDK will wait and retry.",
            file=sys.stderr,
        )


_client = genai.Client(  # reads GEMINI_API_KEY from the environment
    http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(
            attempts=6,           # 1 original request + up to 5 retries
            initial_delay=5.0,    # seconds before the first retry
            max_delay=60.0,       # cap between retries
            http_status_codes=[429, 500, 503],
        ),
        client_args={"event_hooks": {"response": [_on_http_response]}},
    )
)

_CONFIG = types.GenerateContentConfig(
    system_instruction=SYSTEM_INSTRUCTION,
    tools=TOOLS,
    automatic_function_calling=types.AutomaticFunctionCallingConfig(
        maximum_remote_calls=MAX_MODEL_CALLS,
    ),
)


def _tool_calls_from_history(history: list[types.Content] | None) -> list[dict]:
    """Every function call Gemini made, in order, from the AFC history."""
    calls: list[dict] = []
    for content in history or []:
        for part in content.parts or []:
            if part.function_call:
                calls.append({"name": part.function_call.name, "args": dict(part.function_call.args or {})})
    return calls


def answer(question: str) -> dict:
    """Answer one question. Returns the text and the tools Gemini called."""
    hits_before = _rate_limit_hits
    response = _client.models.generate_content(model=MODEL, contents=question, config=_CONFIG)

    history = response.automatic_function_calling_history or []
    tool_calls = _tool_calls_from_history(history)
    # History alternates model turns (function calls) and user turns (results);
    # the final response is one more model call on top of those.
    model_calls = sum(1 for c in history if c.role == "model") + 1

    # If the last response still asks for a tool, AFC ran out of model calls.
    pending = response.function_calls or []
    if pending:
        tool_calls += [{"name": fc.name, "args": dict(fc.args or {}), "not_executed": True} for fc in pending]

    return {
        "question": question,
        "answer": None if pending else response.text,
        "stopped_reason": "max_model_calls_reached" if pending else "final_answer",
        "tool_calls": tool_calls,
        "model": MODEL,
        "model_calls": model_calls,
        "rate_limit_hits": _rate_limit_hits - hits_before,
    }
