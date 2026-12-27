from __future__ import annotations

from hashlib import sha256
import re
from typing import Iterable, Mapping


def clean_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def make_paper_id(title: str, abstract: str) -> str:
    """Create a stable source identifier without exposing source-specific data."""
    canonical = "\n".join((clean_text(title).casefold(), clean_text(abstract).casefold()))
    return sha256(canonical.encode("utf-8")).hexdigest()[:16]


def prepare_documents(records: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    documents: list[dict[str, object]] = []
    seen_ids: set[str] = set()

    for record in records:
        title = clean_text(record.get("title"))
        abstract = clean_text(record.get("abstract"))
        if not title or not abstract:
            continue

        paper_id = make_paper_id(title, abstract)
        if paper_id in seen_ids:
            continue
        seen_ids.add(paper_id)
        documents.append(
            {
                "paper_id": paper_id,
                "title": title,
                "abstract": abstract,
                "paper_text": f"{title} {abstract}",
            }
        )
    return documents
