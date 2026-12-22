"""Command-line demo.

Usage:
    python -m src.cli "¿Cuánto pago de boleto de ornato si gano Q7,500 al mes?"
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from src.agent import answer


def main() -> None:
    # Windows consoles/pipes may default to cp1252; force UTF-8 for Spanish text.
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Ask the Guatemala City municipal procedures agent.")
    parser.add_argument("question", nargs="+", help="Question in Spanish (quote it).")
    question = " ".join(parser.parse_args().question)

    started = time.perf_counter()
    result = answer(question)
    elapsed = time.perf_counter() - started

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
        f"rate-limit hits={result['rate_limit_hits']} | {elapsed:.1f}s"
    )


if __name__ == "__main__":
    main()
