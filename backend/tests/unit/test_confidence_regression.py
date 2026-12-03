"""
Regression tests for confidence scoring, quality metrics, groundedness, and citations.
Reproduces the -8573% negative confidence bug when cross-encoder logits are negative.
"""
from __future__ import annotations

import math
import pytest

from app.models.query import QueryResponse
from app.models.retrieval import SearchResult
from app.services.confidence.service import ConfidenceScoringService
from app.services.generation.citations import CitationService
from app.services.generation.hallucination import GroundednessVerificationService


def _chunk(
    chunk_id: str,
    score: float,
    content: str = "Service limit is the lowest acceptable performance level.",
    file_name: str = "hyundai-r215l-smart-maintenance-standard-manual.pdf",
    document_id: str = "8e3c0a08-0684-45da-ae32-cb9bb1b46d27",
    page_number: int = 3,
    metadata: dict | None = None,
) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        score=score,
        content=content,
        file_name=file_name,
        document_id=document_id,
        page_number=page_number,
        metadata=metadata or {},
    )


class TestConfidenceScoreRegression:
    """Reproduce and guard against invalid confidence scores."""

    def setup_method(self):
        self.scorer = ConfidenceScoringService()

    def test_negative_cross_encoder_logit_never_produces_negative_confidence(self):
        """
        REGRESSION: Exact observed bug where cross-encoder logit -2.812
        was divided by 0.0328 -> -85.73 -> -8573% in UI.
        """
        evidence = [
            _chunk("c1", score=-2.812, metadata={"_score_type": "cross_encoder_logit"}),
            _chunk("c2", score=-4.273, metadata={"_score_type": "cross_encoder_logit"}),
        ]
        res = self.scorer.score("What does the manual state about service limit definition?", evidence)
        assert math.isfinite(res.score)
        assert 0.0 <= res.score <= 1.0, f"Score out of [0, 1] range: {res.score}"
        assert res.percentage is None or (0 <= res.percentage <= 100)

    def test_negative_raw_score_without_metadata_never_negative(self):
        """Even without _score_type metadata, negative raw scores must never yield negative confidence."""
        evidence = [_chunk("c1", score=-1.1034)]
        res = self.scorer.score("service limit definition", evidence)
        assert math.isfinite(res.score)
        assert 0.0 <= res.score <= 1.0

    def test_positive_logit_greater_than_one_never_exceeds_100_percent(self):
        """Raw cross-encoder logits > 1.0 (e.g. 4.5, 8.9) must never yield score > 1.0."""
        evidence = [_chunk("c1", score=8.9, metadata={"_score_type": "cross_encoder_logit"})]
        res = self.scorer.score("engine speed in H mode", evidence)
        assert math.isfinite(res.score)
        assert 0.0 <= res.score <= 1.0
        assert res.level in ("HIGH", "MEDIUM", "LOW", "NOT_ASSESSED")

    def test_rrf_score_scale_handled_properly(self):
        """RRF fusion scores in (0, 0.05] scale cleanly."""
        evidence = [_chunk("c1", score=0.032, metadata={"_score_type": "rrf"})]
        res = self.scorer.score("query", evidence)
        assert 0.0 <= res.score <= 1.0
        assert res.level == "HIGH"

    def test_cosine_similarity_scale(self):
        evidence = [_chunk("c1", score=0.85, metadata={"_score_type": "cosine_similarity"})]
        res = self.scorer.score("query", evidence)
        assert 0.0 <= res.score <= 1.0
        assert res.level == "HIGH"

    def test_cosine_distance_conversion(self):
        """Cosine distance near 0 means high similarity; near 2 means low similarity."""
        near = [_chunk("c1", score=0.15, metadata={"_score_type": "cosine_distance"})]
        far = [_chunk("c2", score=1.8, metadata={"_score_type": "cosine_distance"})]
        res_near = self.scorer.score("query", near)
        res_far = self.scorer.score("query", far)
        assert 0.0 <= res_near.score <= 1.0
        assert 0.0 <= res_far.score <= 1.0
        assert res_near.score > res_far.score

    def test_bm25_score_normalization(self):
        evidence = [_chunk("c1", score=14.2, metadata={"_score_type": "bm25"})]
        res = self.scorer.score("query", evidence)
        assert 0.0 <= res.score <= 1.0

    def test_empty_evidence_returns_low_or_not_assessed_zero(self):
        res = self.scorer.score("query", [])
        assert res.score == 0.0
        assert res.level in ("LOW", "NOT_ASSESSED")

    @pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_scores_handled_safely(self, bad_val: float):
        evidence = [_chunk("c1", score=bad_val)]
        res = self.scorer.score("query", evidence)
        assert math.isfinite(res.score)
        assert 0.0 <= res.score <= 1.0
        assert res.level in ("LOW", "NOT_ASSESSED")

    def test_query_response_rejects_negative_and_over_100_confidence(self):
        """Backend Pydantic model must validate confidence_score in [0, 1] and percentage in [0, 100]."""
        with pytest.raises(Exception):
            QueryResponse(
                answer="test",
                confidence="LOW",
                confidence_score=-85.73,
                trace_id="tr_1",
                retrieval_strategy="test",
                latency_ms=10,
            )
        with pytest.raises(Exception):
            QueryResponse(
                answer="test",
                confidence="HIGH",
                confidence_score=4.5,
                trace_id="tr_1",
                retrieval_strategy="test",
                latency_ms=10,
            )


class TestCitationCleanlinessRegression:
    """Ensure storage UUID prefixes are stripped and duplicates removed."""

    def test_uuid_prefixed_filename_is_cleaned(self):
        svc = CitationService()
        evidence = [
            _chunk(
                "c1",
                score=0.8,
                file_name="01cceeb6d2ff485d8174524a422d2659_hyundai-r215l-smart-foreword-manual.pdf",
                document_id="153a273b-4cee-4763-bde4-0ad241d7930b",
                page_number=1,
            )
        ]
        citations, sources = svc.map_citations("Service manual structure.", evidence)
        assert len(citations) == 1
        assert not citations[0].file_name.startswith("01cceeb6")
        assert citations[0].file_name == "hyundai-r215l-smart-foreword-manual.pdf"
        assert sources[0].file_name == "hyundai-r215l-smart-foreword-manual.pdf"

    def test_duplicate_chunk_ids_deduplicated(self):
        svc = CitationService()
        evidence = [
            _chunk("c1", score=0.9, content="Service limit is the lowest acceptable level."),
            _chunk("c1", score=0.9, content="Service limit is the lowest acceptable level."),
        ]
        citations, sources = svc.map_citations("Service limit.", evidence)
        assert len(citations) == 1
        assert len(sources) == 1
