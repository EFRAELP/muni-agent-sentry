"""Load the Markdown corpus, split it into section chunks and build a BM25 index.

Each file in docs_corpus/ has a small front-matter header (id, title,
source_url, source_type, ...) followed by Markdown with "## " sections.
Every section becomes one searchable chunk.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

CORPUS_DIR = Path(__file__).resolve().parent.parent / "docs_corpus"

# Common Spanish function words, written WITHOUT accents because the
# tokenizer strips accents before filtering. Domain words (costo, agua,
# requisitos...) are deliberately NOT here: they carry the meaning.
SPANISH_STOPWORDS = frozenset(
    """
    a al algo algun alguna algunos ante antes aqui asi cada como con contra cual
    cuales cuando de del desde donde durante e el ella ellas ellos en entre era
    es esa esas ese eso esos esta estan estas este esto estos fue fueron ha han
    hasta hay la las le les lo los mas me mi mis mucho muy nada ni no nos o otra
    otro para pero poco por porque pues que quien se sea segun ser si sin sobre
    solo son su sus tambien tan te tiene tienen todo todos tu tus un una uno
    unos usted y ya yo
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase, strip accents, split on non-alphanumerics, drop stopwords."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    no_accents = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return [tok for tok in _TOKEN_RE.findall(no_accents) if tok not in SPANISH_STOPWORDS]


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    source_url: str
    source_type: str
    retrieved: str
    body: str  # full Markdown after the header


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    title: str
    section: str
    source_url: str
    source_type: str
    text: str


def _parse_file(path: Path) -> Document:
    """Split a corpus file into its '---' header and its Markdown body."""
    raw = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, flags=re.DOTALL)
    if not match:
        raise ValueError(f"{path.name}: missing '---' header block")
    header_text, body = match.groups()

    header: dict[str, str] = {}
    for line in header_text.splitlines():
        key, sep, value = line.partition(":")
        if sep:
            header[key.strip()] = value.strip()

    missing = {"id", "title", "source_url", "source_type"} - header.keys()
    if missing:
        raise ValueError(f"{path.name}: header is missing {sorted(missing)}")

    return Document(
        id=header["id"],
        title=header["title"],
        source_url=header["source_url"],
        source_type=header["source_type"],
        retrieved=header.get("retrieved", ""),
        body=body.strip(),
    )


def _split_sections(doc: Document) -> list[Chunk]:
    """One chunk per '## ' section. Text before the first section is 'Overview'."""
    parts = re.split(r"^## +(.+)$", doc.body, flags=re.MULTILINE)
    # re.split with one capture group returns: [preamble, title1, body1, title2, body2, ...]
    sections = [("Overview", parts[0])] + list(zip(parts[1::2], parts[2::2]))
    return [
        Chunk(
            doc_id=doc.id,
            title=doc.title,
            section=name.strip(),
            source_url=doc.source_url,
            source_type=doc.source_type,
            text=text.strip(),
        )
        for name, text in sections
        if text.strip()
    ]


class CorpusIndex:
    """In-memory documents + BM25 index over their section chunks."""

    def __init__(self, corpus_dir: Path = CORPUS_DIR) -> None:
        paths = sorted(corpus_dir.glob("*.md"))
        if not paths:
            raise FileNotFoundError(f"No .md files found in {corpus_dir}")
        self.documents: dict[str, Document] = {}
        for path in paths:
            doc = _parse_file(path)
            self.documents[doc.id] = doc

        self.chunks: list[Chunk] = [c for d in self.documents.values() for c in _split_sections(d)]
        # The title and section name are indexed along with the text, so a query
        # like "boleto de ornato costo" matches the right document AND section.
        self._bm25 = BM25Okapi([tokenize(f"{c.title} {c.section} {c.text}") for c in self.chunks])

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        """Return up to k (chunk, score) pairs with a positive BM25 score, best first."""
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(zip(self.chunks, scores), key=lambda pair: pair[1], reverse=True)
        return [(chunk, float(score)) for chunk, score in ranked[:k] if score > 0]

    def get(self, doc_id: str) -> Document | None:
        return self.documents.get(doc_id)
