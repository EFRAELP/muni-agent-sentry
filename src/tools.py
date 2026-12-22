"""Tools the Gemini agent can call.

google-genai turns each function into a tool declaration automatically:
the function name, the type hints and the WHOLE docstring are sent to the
model, which uses them to decide when (and with what arguments) to call it.
So the docstrings below are written for the model, not only for humans.

Return values must be JSON-serializable (dicts, lists, str, numbers).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from src.corpus import CorpusIndex

# Built once, when this module is first imported (i.e. at agent startup).
_INDEX = CorpusIndex()

SEARCH_TOP_K = 5
ORNATO_DOC_ID = "boleto-de-ornato"


# --------------------------------------------------------------------------
# Tool 1: search
# --------------------------------------------------------------------------
def search_documents(query: str) -> dict:
    """Search the corpus of Guatemala City municipal procedures (EMPAGUA water
    services, boleto de ornato, construction licenses, civil marriage, online
    payments) and return the 5 most relevant fragments.

    Call this first for any question about requirements, steps, costs, offices,
    schedules or phone numbers. Each fragment is one section (Requirements,
    Steps, Cost, Where, Notes or Overview) of one document.

    Args:
        query: Short Spanish keywords: the name of the procedure plus what is
            being asked (requisitos, pasos, costo, dirección, horario, plazo).
            Format example only: "permiso de eventos horario".

    Returns:
        A dict with "results": a list of fragments, each with doc_id, title,
        section, source_url, source_type ("official" or "unverified"), score
        and text. If nothing matches, "results" is empty and "message" explains it.
    """
    hits = _INDEX.search(query, k=SEARCH_TOP_K)
    results = [
        {
            "doc_id": chunk.doc_id,
            "title": chunk.title,
            "section": chunk.section,
            "source_url": chunk.source_url,
            "source_type": chunk.source_type,
            "score": round(score, 3),
            "text": chunk.text,
        }
        for chunk, score in hits
    ]
    response: dict = {"query": query, "results": results}
    if not results:
        response["message"] = "No relevant fragments found. Try other Spanish keywords."
    return response


# --------------------------------------------------------------------------
# Tool 2: full document
# --------------------------------------------------------------------------
def get_procedure(procedure_id: str) -> dict:
    """Return the full document of one municipal procedure, with all its
    sections (Requirements, Steps, Cost, Where, Notes).

    Use it when the search fragments are not enough to answer completely.

    Args:
        procedure_id: The document id, copied exactly from the "doc_id" field
            of a search_documents result (lowercase words joined by hyphens).

    Returns:
        A dict with doc_id, title, source_url, source_type, retrieved and
        content (Markdown). If the id does not exist, a dict with "error" and
        the list of "available_ids".
    """
    doc = _INDEX.get(procedure_id.strip())
    if doc is None:
        return {
            "error": f"No procedure with id '{procedure_id}'.",
            "available_ids": sorted(_INDEX.documents),
        }
    return {
        "doc_id": doc.id,
        "title": doc.title,
        "source_url": doc.source_url,
        "source_type": doc.source_type,
        "retrieved": doc.retrieved,
        "content": doc.body,
    }


# --------------------------------------------------------------------------
# Tool 3: boleto de ornato calculator
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Bracket:
    label: str           # row label as written in the corpus table
    low: float           # inclusive lower bound (GTQ / month)
    high: float | None   # inclusive upper bound; None = "en adelante"
    fee: float | None    # yearly fee in GTQ; None = exempt


_MONEY_RE = re.compile(r"Q\s?([\d,]+\.\d{2})")


def _money(text: str) -> list[float]:
    return [float(m.replace(",", "")) for m in _MONEY_RE.findall(text)]


def _load_ornato_brackets() -> list[Bracket]:
    """Parse the fee table in docs_corpus/boleto-de-ornato.md (Decreto 121-96, art. 9).

    Reading it from the corpus keeps ONE source of truth: if the document is
    corrected, the calculator follows automatically.
    """
    doc = _INDEX.get(ORNATO_DOC_ID)
    if doc is None:
        raise RuntimeError(f"Corpus document '{ORNATO_DOC_ID}' not found")

    brackets: list[Bracket] = []
    for line in doc.body.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 2 or not cells[0].startswith(("De ", "Hasta ")):
            continue  # not a data row (header, separator, other text)
        income_cell, fee_cell = cells
        bounds = _money(income_cell)
        fees = _money(fee_cell)
        if income_cell.startswith("Hasta "):
            low, high = 0.0, bounds[0]
        elif "en adelante" in income_cell:
            low, high = bounds[0], None
        else:
            low, high = bounds[0], bounds[1]
        brackets.append(Bracket(label=income_cell, low=low, high=high, fee=fees[0] if fees else None))

    if len(brackets) < 2:
        raise RuntimeError("Could not parse the boleto de ornato table from the corpus")
    return brackets


ORNATO_BRACKETS = _load_ornato_brackets()


def _find_bracket(income: float) -> Bracket | None:
    """Bracket whose inclusive range contains income, or None (e.g. a gap like Q500.005)."""
    for b in ORNATO_BRACKETS:
        if b.low <= income and (b.high is None or income <= b.high):
            return b
    return None


def _ambiguity_note(income: float, bracket) -> str | None:
    # No matching bracket: income is outside the decree's table
    if bracket is None:
        return ("La tabla del Decreto 121-96 no cubre este ingreso; "
                "la fuente no permite determinar el monto.")
    # The source prints this bracket's upper bound as "Q. 5.00.00" (typo).
    # We read it as Q500.00 because the next bracket starts at Q500.01.
    if bracket.high == 500.00:
        return ("La fuente escribe el límite de este tramo como 'Q. 5.00.00' "
                "(error tipográfico); se interpretó como Q500.00.")
    return None


def estimate_ornato_fee(monthly_income_gtq: float) -> dict:
    """Compute the yearly Boleto de Ornato fee for a person's monthly income,
    using the fee table of Decreto 121-96 (Ley de Arbitrio de Ornato Municipal,
    article 9) stored in the corpus document "boleto-de-ornato".

    Call this whenever the user asks how much boleto de ornato they must pay
    and gives their monthly income (salary). Do not compute the fee yourself.

    Args:
        monthly_income_gtq: Monthly income in Guatemalan quetzales (GTQ).
            If income varies, use the monthly average of the last year.

    Returns:
        A dict with the matched bracket, fee_gtq (null if exempt or not
        determined), exempt flag, citation, source doc_id and source_url,
        an ambiguity_note (null when the bracket is clear) and legal notes.
    """
    # Validate the raw value: round(-0.001, 2) is -0.0, which would pass "< 0".
    if not math.isfinite(monthly_income_gtq) or monthly_income_gtq < 0:
        return {"error": "monthly_income_gtq must be a finite number, zero or positive."}

    income = round(monthly_income_gtq, 2)  # money has cents; removes float gaps between brackets

    doc = _INDEX.get(ORNATO_DOC_ID)
    bracket = _find_bracket(income)
    return {
        "monthly_income_gtq": income,
        "bracket": bracket.label if bracket else None,
        "fee_gtq": bracket.fee if bracket else None,
        "exempt": bool(bracket and bracket.fee is None),
        "ambiguity_note": _ambiguity_note(income, bracket),
        "citation": "Decreto 121-96, artículo 9 (tabla); exenciones en artículo 13",
        "source_doc_id": ORNATO_DOC_ID,
        "source_url": doc.source_url if doc else None,
        "source_type": doc.source_type if doc else None,
        "legal_notes": [
            "Exentos (art. 13): mayores de 65 años, personas que no pueden trabajar y sin ingresos, "
            "jubilados, e ingresos mensuales de hasta Q300.00.",
            "Plazo (art. 3): enero y febrero; prórroga máxima hasta el último día de marzo.",
            "Multa por pago tardío (art. 5): 100% del valor del boleto.",
        ],
    }


# The list handed to Gemini as tools (order does not matter to the model).
TOOLS = [search_documents, get_procedure, estimate_ornato_fee]
