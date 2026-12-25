"""Sentry setup for the agent (sentry-sdk 3.x).

What gets traced:
- GoogleGenAIIntegration: one `gen_ai.chat` span around each
  client.models.generate_content() call (with AFC that one span covers ALL
  model round-trips), plus one `gen_ai.execute_tool` span per tool run.
- Httpx2Integration: one `http.client` span per HTTP request to Gemini,
  including every retry (google-genai 3.x uses the httpx2 client).
- Our own `gen_ai.invoke_agent` span, created in src/agent.py:answer().
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import sentry_sdk
from dotenv import load_dotenv
from sentry_sdk.integrations.google_genai import GoogleGenAIIntegration
from sentry_sdk.integrations.httpx2 import Httpx2Integration

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# v1   = first traced run (hung: no request timeout)
# v1.1 = same agent + 180 s request timeout (baseline)
# v2   = the fix from step 6
RELEASE = "muni-agent@v1.1"
ENVIRONMENT = "local"

# Values that must never leave this machine inside a span.
_SECRET_ENV_VARS = ("GEMINI_API_KEY",)
_FILTERED = "[Filtered]"

# Counters printed by the CLI: spans checked, and secrets removed (should stay 0).
spans_checked = 0
secrets_scrubbed = 0


def _scrub(value: Any, secrets: list[str]) -> Any:
    """Replace any secret substring inside a string attribute value."""
    global secrets_scrubbed
    if isinstance(value, str):
        for secret in secrets:
            if secret in value:
                secrets_scrubbed += 1
                value = value.replace(secret, _FILTERED)
    return value


def _before_send_span(span: dict, hint: dict) -> dict:
    """Last check before a span is sent: strip secrets from name and attributes."""
    global spans_checked
    spans_checked += 1
    secrets =[s for s in (os.getenv(name) for name in _SECRET_ENV_VARS) if s]
    span["name"] = _scrub(span.get("name", ""), secrets)
    attributes = span.get("attributes") or {}
    for key, value in attributes.items():
        attributes[key] = _scrub(value, secrets)
    return span


def init_sentry() -> bool:
    """Initialize Sentry once at startup. Returns False if SENTRY_DSN is missing."""
    dsn = os.getenv("SENTRY_DSN")
    if not dsn:
        print("[sentry] SENTRY_DSN not set; tracing disabled.", file=sys.stderr)
        return False

    sentry_sdk.init(
        dsn=dsn,
        release=RELEASE,
        environment=ENVIRONMENT,
        traces_sample_rate=1.0,
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
        integrations=[GoogleGenAIIntegration(), Httpx2Integration()],
        trace_propagation_targets=[],
        before_send_span=_before_send_span,
    )
    return True
