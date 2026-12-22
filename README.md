# muni-agent-sentry

A small RAG agent that answers questions about municipal procedures in Guatemala
(requirements, steps, fees, where to go), built with Gemini and instrumented with
**Sentry Agent Tracing**. Entry for the DEV
[Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02).

> Status: work in progress.

## Project layout

```
src/          Agent code (ingestion, retrieval, tools, answer generation)
docs_corpus/  Public (or clearly marked sample) documents about municipal procedures
scripts/      Baseline / after runs used to measure latency, tokens and cost
```

## Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # then fill in GEMINI_API_KEY and SENTRY_DSN
```

## Data

Only public documents or clearly labeled sample documents are used. No private data.
