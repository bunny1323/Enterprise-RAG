"""
Unit tests verifying citation and page-number accuracy and consistency.
"""
import pytest
from app.models.retrieval import SearchResult
from app.services.generation.citations import CitationService


@pytest.fixture
def citation_service() -> CitationService:
    return CitationService()


def test_citation_retains_page_number_and_pdf_page_number(citation_service: CitationService):
    item = SearchResult(
        chunk_id="chunk-001",
        content="The main relief valve pressure is 330 kg/cm2.",
        page_number=42,
        document_id="doc-hyd-01",
        file_name="Hydraulic_System.pdf",
    )
    citations, sources = citation_service.map_citations(
        answer="The main relief valve pressure is 330 kg/cm2.",
        evidence=[item],
    )
    assert len(citations) == 1
    assert citations[0].page_number == 42
    assert citations[0].pdf_page_number == 42
    assert citations[0].document_id == "doc-hyd-01"
    assert citations[0].file_name == "Hydraulic_System.pdf"
    assert citations[0].chunk_id == "chunk-001"
    assert "330 kg/cm2" in citations[0].snippet

    assert len(sources) == 1
    assert sources[0].page_number == 42
    assert sources[0].pdf_page_number == 42
    assert sources[0].document_id == "doc-hyd-01"


def test_citation_resolves_printed_page_number_from_item(citation_service: CitationService):
    item = SearchResult(
        chunk_id="chunk-002",
        content="Standard track shoe tension sag is 25 to 30 mm.",
        page_number=18,
        printed_page_number="7-3",
        document_id="doc-maint-01",
        file_name="Maintenance_Standard.pdf",
    )
    citations, sources = citation_service.map_citations(
        answer="Standard track shoe tension sag is 25 to 30 mm.",
        evidence=[item],
    )
    assert len(citations) == 1
    assert citations[0].page_number == 18
    assert citations[0].pdf_page_number == 18
    assert citations[0].printed_page_number == "7-3"

    assert len(sources) == 1
    assert sources[0].printed_page_number == "7-3"


def test_citation_resolves_printed_page_number_from_metadata(citation_service: CitationService):
    item = SearchResult(
        chunk_id="chunk-003",
        content="Pilot pump relief pressure is 35 bar.",
        page_number=55,
        document_id="doc-mech-01",
        file_name="Mechatronics_System.pdf",
        metadata={"printed_page_number": "5-12"},
    )
    citations, sources = citation_service.map_citations(
        answer="Pilot pump relief pressure is 35 bar.",
        evidence=[item],
    )
    assert len(citations) == 1
    assert citations[0].page_number == 55
    assert citations[0].pdf_page_number == 55
    assert citations[0].printed_page_number == "5-12"

    assert len(sources) == 1
    assert sources[0].printed_page_number == "5-12"


def test_citation_no_printed_page_defaults_to_none(citation_service: CitationService):
    item = SearchResult(
        chunk_id="chunk-004",
        content="Swing motor displacement specification.",
        page_number=10,
        document_id="doc-gen-01",
    )
    citations, sources = citation_service.map_citations(
        answer="Swing motor displacement specification.",
        evidence=[item],
    )
    assert len(citations) == 1
    assert citations[0].printed_page_number is None
    assert citations[0].page_number == 10
    assert citations[0].pdf_page_number == 10


def test_multiple_citations_preserve_distinct_pages_and_sources(citation_service: CitationService):
    item1 = SearchResult(
        chunk_id="c1",
        content="Engine oil capacity is 25 liters.",
        page_number=12,
        document_id="doc-maint",
        file_name="Maintenance.pdf",
        printed_page_number="2-1",
    )
    item2 = SearchResult(
        chunk_id="c2",
        content="Hydraulic oil tank refill capacity is 160 liters.",
        page_number=15,
        document_id="doc-hyd",
        file_name="Hydraulics.pdf",
        printed_page_number="4-5",
    )
    citations, sources = citation_service.map_citations(
        answer="Engine oil is 25L and hydraulic oil is 160L.",
        evidence=[item1, item2],
    )
    assert len(citations) == 2
    assert citations[0].page_number == 12
    assert citations[0].printed_page_number == "2-1"
    assert citations[0].file_name == "Maintenance.pdf"

    assert citations[1].page_number == 15
    assert citations[1].printed_page_number == "4-5"
    assert citations[1].file_name == "Hydraulics.pdf"

    assert len(sources) == 2
