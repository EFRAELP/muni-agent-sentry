"""Command-line demo.

Usage:
    python -m src.cli "¿Cuánto pago de boleto de ornato si gano Q7,500 al mes?"
    python -m src.cli "pregunta 1" "pregunta 2"   # same session = same conversation id
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from datetime import datetime

import sentry_sdk

from src import observability

# Initialize Sentry BEFORE importing the agent, so the integrations are in
# place before the Gemini client and tools are created.
observability.init_sentry()

from src.agent import answer  # noqa: E402  (import after init on purpose)


def _print_result(result: dict, elapsed: float) -> None:
    print(result["answer"] or f"(No final answer: {result['stopped_reason']})")

    print("\n--- Tools called (in order) ---")
    if not result["tool_calls"]:
        print("(none)")
    for i, call in enumerate(result["tool_calls"], start=1):
        args = json.dumps(call["args"], ensure_ascii=False)
        flag = "  [NOT EXECUTED: model-call limit reached]" if call.get("not_executed") else ""
        print(f"{i}. {call['name']}({args}){flag}")

    print(
        f"\nmodel={result['model']} | model calls={result['model_calls']} | "
        f"retryable HTTP errors={result['http_retryable_errors']} | {elapsed:.1f}s | "
        f"trace_id={result['trace_id']}"
    )


def main() -> None:
    # Windows consoles/pipes may default to cp1252; force UTF-8 for Spanish text.
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Ask the Guatemala City municipal procedures agent.")
    parser.add_argument("questions", nargs="+", help="One or more questions in Spanish (quote each one).")
    questions = parser.parse_args().questions

    # One id per CLI session: every question in this run is one conversation.
    conversation_id = f"cli-{uuid.uuid4().hex[:12]}"
    print(f"[session] conversation_id={conversation_id}", file=sys.stderr)

    failures = 0
    try:
        for i, question in enumerate(questions):
            if len(questions) > 1:
                print(f"\n{'=' * 60}\nQ{i + 1}: {question}\n{'=' * 60}")
            print(f"[start] {datetime.now():%H:%M:%S}")
            started = time.perf_counter()
            try:
                result = answer(question, conversation_id=conversation_id)
            except Exception as exc:
                # Not silent: report to Sentry (deduplicated if the GenAI
                # integration already captured it), print it, go on.
                failures += 1
                event_id = sentry_sdk.capture_exception(exc)
                print(f"[error] {type(exc).__name__}: {exc} | sentry event_id={event_id}")
            else:
                _print_result(result, time.perf_counter() - started)
            print(f"[end]   {datetime.now():%H:%M:%S} ({time.perf_counter() - started:.1f}s)")
    finally:
        # Short-lived process: send buffered spans before exiting.
        sentry_sdk.flush(timeout=10)
        print(
            f"[sentry] flushed | spans checked: {observability.spans_checked} | "
            f"secrets scrubbed: {observability.secrets_scrubbed}",
            file=sys.stderr,
        )
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
