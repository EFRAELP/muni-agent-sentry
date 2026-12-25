"""The municipal-procedures agent: one entry point, answer(question).

Flow (all inside ONE generate_content call thanks to automatic function calling):
  1. Gemini reads the question + system instruction + tool declarations.
  2. If it asks for a tool, the SDK runs our Python function and sends the
     result back to Gemini. This repeats until Gemini writes a final answer
     or MAX_MODEL_CALLS is reached.
  3. We return the final text plus the list of tools Gemini called.

Tracing: answer() opens a manual `gen_ai.invoke_agent` span. Sentry's
GoogleGenAIIntegration adds the `gen_ai.chat` and `gen_ai.execute_tool`
spans under it, and Httpx2Integration adds one span per HTTP request.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import sentry_sdk
import sentry_sdk.ai
from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.tools import TOOLS

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

AGENT_NAME = "muni-agent"
MODEL = os.environ["GEMINI_MODEL"]
PROVIDER = "gcp.gemini"  # same value Sentry's GoogleGenAIIntegration uses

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

# --- Retries (free tier) -----------------------------------------------------
# Same status codes google-genai retries by default. The SDK waits with
# exponential backoff between attempts (HttpRetryOptions).
RETRYABLE_STATUS_CODES = (408, 429, 500, 502, 503, 504, 529)
_http_retryable_errors = 0

# Per-request timeout. google-genai expects MILLISECONDS here. A timeout raises
# httpx2.TimeoutException, which the SDK treats as transient and retries.
# Without it, a request the server never answers would wait forever (v1 hang).
REQUEST_TIMEOUT_MS = 180_000


def _on_http_response(response: Any) -> None:
    """httpx2 response hook: make every failed HTTP response visible on stderr.

    google-genai 3.x uses httpx2 (an httpx fork with the same API), so the
    response is an httpx2.Response; we only read its status_code.
    """
    global _http_retryable_errors
    code = response.status_code
    if code in RETRYABLE_STATUS_CODES:
        _http_retryable_errors += 1
        print(
            f"[http-retry] Gemini returned {code} (retryable error #{_http_retryable_errors}); "
            "the SDK will wait and retry if attempts remain.",
            file=sys.stderr,
        )
    elif code >= 400:
        print(f"[http-error] Gemini returned {code}; this status is not retried.", file=sys.stderr)


_client = genai.Client(  # reads GEMINI_API_KEY from the environment
    http_options=types.HttpOptions(
        timeout=REQUEST_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(
            attempts=6,           # 1 original request + up to 5 retries
            initial_delay=5.0,    # seconds before the first retry
            max_delay=60.0,       # cap between retries
            http_status_codes=list(RETRYABLE_STATUS_CODES),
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


def answer(question: str, conversation_id: str | None = None) -> dict:
    """Answer one question. Returns the text and the tools Gemini called.

    conversation_id groups several answers of one session in Sentry's
    Conversations view.
    """
    if conversation_id:
        sentry_sdk.ai.set_conversation_id(conversation_id)
    errors_before = _http_retryable_errors

    with sentry_sdk.start_span(
        name=f"invoke_agent {AGENT_NAME}",
        attributes={
            "sentry.op": "gen_ai.invoke_agent",
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.request.model": MODEL,
            "gen_ai.provider.name": PROVIDER,
            "gen_ai.input.messages": json.dumps([{"role": "user", "content": question}], ensure_ascii=False),
        },
    ) as agent_span:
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

        text = None if pending else response.text
        stopped_reason = "max_model_calls_reached" if pending else "final_answer"
        retryable_errors = _http_retryable_errors - errors_before

        if response.model_version:
            agent_span.set_attribute("gen_ai.response.model", response.model_version)
        agent_span.set_attribute(
            "gen_ai.output.messages",
            json.dumps([{"role": "assistant", "content": text or ""}], ensure_ascii=False),
        )
        # Custom attributes (our own namespace) to filter and group in Sentry.
        agent_span.set_attribute("muni.model_calls", model_calls)
        agent_span.set_attribute("muni.tool_calls", len(tool_calls))
        agent_span.set_attribute("muni.tool_names", ",".join(c["name"] for c in tool_calls))
        agent_span.set_attribute("muni.stopped_reason", stopped_reason)
        agent_span.set_attribute("muni.http_retryable_errors", retryable_errors)

    return {
        "question": question,
        "answer": text,
        "stopped_reason": stopped_reason,
        "tool_calls": tool_calls,
        "model": MODEL,
        "model_calls": model_calls,
        "http_retryable_errors": retryable_errors,
        "trace_id": agent_span.trace_id,
    }
