"""
Confidence Scoring and Quality Metrics Service.

Separates retrieval relevance, evidence coverage, groundedness, citation quality,
and calibrated answer confidence so raw uncalibrated scores (such as negative
cross-encoder logits or unbounded BM25 scores) are never misinterpreted as
probabilities or percentages.
"""
from __future__ import annotations

import math

from pydantic import BaseModel, Field

from app.models.retrieval import SearchResult


class QualityMetrics(BaseModel):
    """Independently inspectable RAG quality indicators (each in [0.0, 1.0])."""

    retrieval_relevance: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    groundedness_score: float = Field(default=0.0, ge=0.0, le=1.0)
    citation_quality: float = Field(default=0.0, ge=0.0, le=1.0)
    answer_confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class ConfidenceResult(BaseModel):
    """Calibrated confidence assessment."""

    level: str  # "HIGH" | "MEDIUM" | "LOW" | "NOT_ASSESSED"
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    percentage: int | None = Field(default=None, ge=0, le=100)
    reason: str
    metrics: QualityMetrics = Field(default_factory=QualityMetrics)


def _sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def normalize_retrieval_score(item: SearchResult) -> tuple[float | None, str]:
    """
    Convert a single SearchResult's raw score into a calibrated [0.0, 1.0]
    retrieval relevance score based on its score provenance.

    Returns (normalized_score_or_None, score_type).
    """
    raw = item.score
    if raw is None or not isinstance(raw, (int, float)) or not math.isfinite(raw):
        return None, "non_finite"

    meta = item.metadata if isinstance(item.metadata, dict) else {}
    score_type = str(meta.get("_score_type") or "").strip().lower()

    # Infer score scale when explicit provenance is absent
    if not score_type:
        if raw < 0.0 or raw > 1.0:
            # Unbounded negative or >1.0 scores come from cross-encoder logits or BM25
            score_type = "cross_encoder_logit"
        elif 0.0 <= raw <= 0.05:
            score_type = "rrf"
        else:
            score_type = "cosine_similarity"

    if score_type == "cross_encoder_logit":
        # MS MARCO MiniLM logits are centered around 0 (sigmoid(0)=0.5).
        # Blend sigmoid(logit) with RRF rank agreement if available so a top-ranked
        # multi-channel chunk with a mild negative logit is not penalized to 0.
        ce_prob = _sigmoid(float(raw))
        rrf_raw = meta.get("_rrf_score")
        if isinstance(rrf_raw, (int, float)) and math.isfinite(rrf_raw) and rrf_raw > 0:
            rrf_norm = min(1.0, float(rrf_raw) / 0.0328)
            combined = 0.65 * ce_prob + 0.35 * rrf_norm
            return max(0.0, min(1.0, combined)), score_type
        return max(0.0, min(1.0, ce_prob)), score_type

    if score_type == "rrf":
        # Standard k=60 RRF fusion scores sit in (0, ~0.0328]
        norm = min(1.0, max(0.0, float(raw) / 0.0328))
        return norm, score_type

    if score_type == "cosine_distance":
        # Cosine distance in [0, 2]: 0 = identical, 2 = opposite
        norm = max(0.0, min(1.0, 1.0 - (float(raw) / 2.0)))
        return norm, score_type

    if score_type == "bm25":
        # Saturating normalization for unbounded positive BM25 scores
        if raw <= 0:
            return 0.0, score_type
        norm = float(raw) / (float(raw) + 5.0)
        return max(0.0, min(1.0, norm)), score_type

    # Default: cosine_similarity in [0.0, 1.0]
    return max(0.0, min(1.0, float(raw))), score_type


def sanitize_confidence_score(score: float | int | None) -> tuple[float, int | None, str | None]:
    """
    Validate and sanitize a confidence score into ([0.0, 1.0], percentage 0..100, optional level override).
    Protects against legacy cached negative/out-of-range/NaN values.
    """
    if score is None or not isinstance(score, (int, float)) or not math.isfinite(score):
        return 0.0, None, "NOT_ASSESSED"
    clamped = max(0.0, min(1.0, float(score)))
    pct = int(round(clamped * 100))
    return round(clamped, 3), pct, None


class ConfidenceScoringService:
    """
    Stateless confidence and answer-quality scoring engine.
    """

    def score(
        self,
        query: str,
        evidence: list[SearchResult],
    ) -> ConfidenceResult:
        """
        Compute retrieval-stage confidence from normalized retrieval relevance.
        Used for retrieval-only endpoints (/search) and pre-generation gating.
        """
        if not evidence:
            return ConfidenceResult(
                level="LOW",
                score=0.0,
                percentage=0,
                reason="No evidence retrieved",
                metrics=QualityMetrics(),
            )

        norm_scores: list[float] = []
        primary_type = "unknown"
        for idx, item in enumerate(evidence[:5]):
            norm_val, stype = normalize_retrieval_score(item)
            if idx == 0:
                primary_type = stype
            if norm_val is not None:
                norm_scores.append(norm_val)

        if not norm_scores:
            return ConfidenceResult(
                level="NOT_ASSESSED",
                score=0.0,
                percentage=None,
                reason=f"Retrieval score could not be assessed ({primary_type}).",
                metrics=QualityMetrics(),
            )

        top_norm = norm_scores[0]
        # Top-1 weighted with top-3 mean for stability
        top3_mean = sum(norm_scores[:3]) / len(norm_scores[:3])
        retrieval_rel = round(max(0.0, min(1.0, 0.7 * top_norm + 0.3 * top3_mean)), 3)
        pct = int(round(retrieval_rel * 100))

        if retrieval_rel >= 0.70:
            level = "HIGH"
            reason = f"Strong calibrated retrieval relevance ({primary_type}, score={retrieval_rel:.2f})"
        elif retrieval_rel >= 0.45:
            level = "MEDIUM"
            reason = f"Moderate calibrated retrieval relevance ({primary_type}, score={retrieval_rel:.2f})"
        else:
            level = "LOW"
            reason = f"Weak calibrated retrieval relevance ({primary_type}, score={retrieval_rel:.2f})"

        return ConfidenceResult(
            level=level,
            score=retrieval_rel,
            percentage=pct,
            reason=reason,
            metrics=QualityMetrics(
                retrieval_relevance=retrieval_rel,
                answer_confidence=retrieval_rel,
            ),
        )

    def assess_answer(
        self,
        query: str,
        evidence: list[SearchResult],
        verification_status: str,
        groundedness_score: float,
        coverage_status: str = "COMPLETE",
        entities_required: list[str] | None = None,
        entities_found: list[str] | None = None,
        citation_count: int = 0,
        clean_citation_count: int = 0,
        answerable: bool = True,
    ) -> ConfidenceResult:
        """
        Compute final post-generation Answer Confidence from separated quality metrics:
          A. Retrieval relevance
          B. Evidence coverage
          C. Groundedness
          D. Citation quality
        """
        retrieval_res = self.score(query, evidence)
        retrieval_rel = retrieval_res.score

        # B. Evidence coverage
        cov_upper = (coverage_status or "INSUFFICIENT").upper()
        if not answerable or cov_upper == "INSUFFICIENT":
            cov_score = 0.0
        elif cov_upper == "COMPLETE":
            cov_score = 1.0
        else:  # PARTIAL
            req = entities_required or []
            found = entities_found or []
            if req:
                cov_score = max(0.35, min(0.75, len(found) / len(req)))
            else:
                cov_score = 0.55

        # C. Groundedness
        if not isinstance(groundedness_score, (int, float)) or not math.isfinite(groundedness_score):
            ground_score = 0.0
        else:
            ground_score = max(0.0, min(1.0, float(groundedness_score)))

        # D. Citation quality
        if citation_count > 0:
            cit_quality = max(0.0, min(1.0, clean_citation_count / citation_count))
        else:
            cit_quality = 0.0

        verif_upper = (verification_status or "UNSUPPORTED").upper()
        if not answerable or verif_upper == "UNSUPPORTED":
            final_score = 0.0
            level = "LOW"
            reason = "Answer is unsupported by retrieved evidence or failed answerability check."
        else:
            # Weighted combination emphasizing factual groundedness & coverage
            raw_combined = (
                0.45 * ground_score
                + 0.30 * cov_score
                + 0.15 * retrieval_rel
                + 0.10 * cit_quality
            )
            final_score = round(max(0.0, min(1.0, raw_combined)), 3)

            if verif_upper == "PARTIALLY_SUPPORTED":
                # Partially grounded answers can never be HIGH confidence
                final_score = min(final_score, 0.69)
                level = "MEDIUM" if final_score >= 0.40 else "LOW"
                reason = (
                    f"Partially grounded response (groundedness={ground_score:.2f}, "
                    f"coverage={cov_score:.2f}, retrieval={retrieval_rel:.2f})."
                )
            else:
                if final_score >= 0.70 and ground_score >= 0.65 and cov_score >= 0.70:
                    level = "HIGH"
                elif final_score >= 0.45:
                    level = "MEDIUM"
                else:
                    level = "LOW"
                reason = (
                    f"Groundedness={ground_score:.2f}, coverage={cov_score:.2f}, "
                    f"retrieval={retrieval_rel:.2f}, citation_quality={cit_quality:.2f}."
                )

        pct = int(round(final_score * 100))
        metrics = QualityMetrics(
            retrieval_relevance=round(retrieval_rel, 3),
            evidence_coverage=round(cov_score, 3),
            groundedness_score=round(ground_score, 3),
            citation_quality=round(cit_quality, 3),
            answer_confidence=final_score,
        )
        return ConfidenceResult(
            level=level,
            score=final_score,
            percentage=pct,
            reason=reason,
            metrics=metrics,
        )
