import re
from pathlib import Path

from app.config.logging import get_logger
from app.models.query import Citation, SourceRef
from app.models.retrieval import SearchResult

logger = get_logger(__name__)

# Matches 32-char hex or hyphenated UUID storage prefixes (even when nested)
_UUID_PREFIX_RE = re.compile(
    r"^(?:[0-9a-f]{32}_|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}_)+",
    re.IGNORECASE,
)


def clean_document_filename(raw_name: str | None, document_id: str = "") -> str:
    """
    Strip storage UUID prefixes from an uploaded filename while preserving
    the original document name. Never invent a manual name.
    """
    if raw_name and isinstance(raw_name, str):
        cleaned = _UUID_PREFIX_RE.sub("", raw_name.strip())
        if cleaned:
            return cleaned
        return raw_name.strip()
    if document_id:
        return f"Document_{document_id[:8]}"
    return "Unknown Document"


def derive_manual_title(clean_file_name: str) -> str:
    """Derive a human-readable manual title from a clean filename."""
    stem = Path(clean_file_name).stem
    words = re.split(r"[-_]+", stem)
    formatted = []
    for w in words:
        if not w:
            continue
        if any(ch.isdigit() for ch in w) and any(ch.isalpha() for ch in w):
            formatted.append(w.upper())
        else:
            formatted.append(w.capitalize())
    return " ".join(formatted) if formatted else clean_file_name


class CitationService:
    """
    Stateless citation mapping and validation engine.
    """

    def map_citations(
        self,
        answer: str,
        evidence: list[SearchResult],
        document_sections: dict[int, str] | None = None,
        supporting_chunk_ids: set[str] | None = None,
    ) -> tuple[list[Citation], list[SourceRef]]:
        """
        Map evidence chunks to structured Citation objects and unique SourceRefs with strict consistency checks.
        """
        citations: list[Citation] = []
        seen_chunk_ids: set[str] = set()
        sources_seen: set[str] = set()
        sources: list[SourceRef] = []

        citation_evidence = (
            [item for item in evidence if item.chunk_id in supporting_chunk_ids]
            if supporting_chunk_ids is not None
            else evidence
        )
        for item in citation_evidence:
            if item.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(item.chunk_id)

            snippet = item.content[:150] + "..." if len(item.content) > 150 else item.content

            # Source-derived section resolution:
            # Prefer human-readable section_title, then section string, then schema lookup if provided
            sec_name = item.section_title or item.section
            if not sec_name and item.section_number and document_sections:
                sec_name = document_sections.get(item.section_number)

            raw_file_name = (
                item.file_name
                or (item.metadata.get("file_name") if isinstance(item.metadata, dict) else None)
            )
            file_name = clean_document_filename(raw_file_name, item.document_id)
            manual_title = derive_manual_title(file_name)

            # Printed page resolution: check item.printed_page_number or metadata
            printed_page = item.printed_page_number
            if not printed_page and isinstance(item.metadata, dict):
                printed_page = (
                    item.metadata.get("printed_page_number")
                    or item.metadata.get("manual_page_number")
                    or item.metadata.get("printed_page")
                )

            citations.append(
                Citation(
                    document_id=item.document_id,
                    file_name=file_name,
                    manual_title=manual_title,
                    page_number=item.page_number,
                    printed_page_number=printed_page,
                    pdf_page_number=item.page_number,
                    section=sec_name,
                    chunk_id=item.chunk_id,
                    snippet=snippet,
                )
            )

            src_key = f"{item.document_id}::p{item.page_number}"
            if src_key not in sources_seen:
                sources_seen.add(src_key)
                sources.append(
                    SourceRef(
                        document_id=item.document_id,
                        file_name=file_name,
                        manual_title=manual_title,
                        page_number=item.page_number,
                        printed_page_number=printed_page,
                        pdf_page_number=item.page_number,
                    )
                )

        return citations, sources
