"""
Hallucination and Groundedness Verification Service.
Evaluates generated answer against retrieved evidence to verify faithfulness.

Design:
  - Sentence-level overlap uses morphological stemming so that "supplies/supply",
    "adjusting/adjust", "pressurized/pressurize" etc. match correctly.
  - Overlap is primarily evaluated against individual chunks. Pool overlap is only
    used for an observability score and never as a substitute for direct chunk support.
  - Acknowledged-limitation sentences (e.g. "the manual does not specify …") are
    automatically counted as supported — the system is behaving correctly.
  - A sentence is supported only when a single chunk carries the claim:
      • ≥ 75 % overlap with a single chunk, OR
      • a short claim (≤ 3 key terms) has ≥ 33 % overlap with a single chunk.
  - Whole-answer status:
      • SUPPORTED  when ≥ 65 % of sentences are grounded.
      • PARTIALLY_SUPPORTED when at least one chunk was cited.
      • UNSUPPORTED otherwise.
"""
import re

from pydantic import BaseModel

from app.models.retrieval import SearchResult


# ---------------------------------------------------------------------------
# Lightweight suffix stripper (not a full morphological analyser, but good
# enough for technical documentation vocabulary).
# ---------------------------------------------------------------------------
_SUFFIX_ORDER = (
    "tions", "tion", "sion", "ings", "ing", "ness", "ment", "ive",
    "ies", "ied", "ies", "es", "ed", "ly", "al", "ous", "s",
)


def _stem(word: str) -> str:
    """Strip common English suffixes to a normalised root."""
    w = word.lower()
    for suffix in _SUFFIX_ORDER:
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            return w[: -len(suffix)]
    return w


# ---------------------------------------------------------------------------
# Stop-words: generic + document-structure terms that carry no claim content.
# ---------------------------------------------------------------------------
_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "also", "am",
        "an", "and", "any", "are", "as", "at", "be", "because", "been", "before",
        "being", "below", "between", "both", "but", "by", "can", "cannot", "could",
        "did", "do", "does", "doing", "don", "down", "during", "each", "few", "for",
        "from", "further", "had", "has", "have", "having", "he", "her", "here",
        "hers", "herself", "him", "himself", "his", "how", "i", "if", "in", "into",
        "is", "it", "its", "itself", "just", "me", "more", "most", "my", "myself",
        "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other",
        "our", "ours", "ourselves", "out", "over", "own", "same", "she", "should",
        "so", "some", "such", "than", "that", "the", "their", "theirs", "them",
        "themselves", "then", "there", "these", "they", "this", "those", "through",
        "to", "too", "under", "until", "up", "very", "was", "we", "were", "what",
        "when", "where", "which", "while", "who", "whom", "why", "with", "would",
        "you", "your", "yours", "yourself", "yourselves",
        # document-structure stop-words
        "using", "used", "based", "according", "provides", "provided", "refer",
        "refers", "section", "system", "manual", "information", "details",
        "described", "shown", "working", "work", "figure", "table", "page",
        "group", "note", "see", "also", "per", "one", "two", "three", "four",
    }
)

# ---------------------------------------------------------------------------
# Patterns for limitation / disclaimer sentences: treat as inherently supported.
# ---------------------------------------------------------------------------
_DISCLAIMER_RE = re.compile(
    r"""
    \b(?:not|does\s+not|doesn't|cannot\s+be|neither)\s+
        (?:specify|mention|state|contain|provide|detail|cover|describe)\b
    | \bno\s+(?:further|additional|specific|other)\s+(?:information|details|evidence|mention)\b
    | \b(?:refer\s+to|consult|see)\s+(?:the\s+)?manual\b
    | \bmore\s+(?:detailed|specific)\s+information\s+(?:is\s+)?(?:not\s+)?available\b
    | \b(?:not\s+explicitly\s+(?:documented|mentioned|stated|detailed))\b
    | \b(?:not\s+fully\s+covered\s+in\s+the\s+retrieved\s+evidence)\b
    | \b(?:may\s+require\s+consulting)\b
    | \b(?:some\s+details\s+(?:about\s+.*?\s+)?are\s+not\s+available)\b
    | \b(?:verify\s+specific\s+details\s+with\s+the\s+original\s+manuals)\b
    """,
    re.IGNORECASE | re.VERBOSE,
)


class GroundednessResult(BaseModel):
    verification_status: str  # "SUPPORTED" | "PARTIALLY_SUPPORTED" | "UNSUPPORTED"
    score: float
    reason: str
    supported_chunk_ids: list[str] = []
    supported_sentences: list[str] = []


class GroundednessVerificationService:
    """
    Stateless groundedness verifier.
    """

    def verify(
        self,
        answer: str,
        evidence: list[SearchResult],
    ) -> GroundednessResult:
        if not evidence:
            return GroundednessResult(
                verification_status="UNSUPPORTED",
                score=0.0,
                reason="No evidence available to ground the answer.",
            )

        normalized_answer = re.sub(r"\s+", " ", answer.lower()).strip()
        # Hard-coded refusal strings are themselves "supported" — the system acted correctly.
        if normalized_answer in {
            "no relevant evidence was found to answer your question.",
            "the provided evidence does not contain enough information to answer this question.",
            "i don't have enough verified information in the knowledge base to answer this question.",
        }:
            return GroundednessResult(
                verification_status="SUPPORTED",
                score=1.0,
                reason="System correctly acknowledged lack of evidence.",
            )

        # ── Split answer into sentences ────────────────────────────────────────
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+|\n+", answer)
            if s.strip()
        ]
        if not sentences:
            return GroundednessResult(
                verification_status="UNSUPPORTED",
                score=0.0,
                reason="No verifiable answer claims were found.",
            )

        # ── Pre-compute stemmed token sets for each chunk and pool ─────────────
        chunk_stems: dict[str, set[str]] = {}
        pool_stems: set[str] = set()
        for item in evidence:
            raw = (
                f"{item.content or ''} "
                f"{item.file_name or ''} "
                f"{item.section or ''} "
                f"{item.section_title or ''}"
            ).lower()
            stems = {
                _stem(w)
                for w in re.findall(r"\w+", raw)
                if len(w) > 2 and w not in _STOP_WORDS
            }
            chunk_stems[item.chunk_id] = stems
            pool_stems.update(stems)

        # ── Score each sentence ────────────────────────────────────────────────
        sentence_scores: list[float] = []
        supported_chunk_ids: set[str] = set()
        supported_sentences: list[str] = []
        unsupported_sentences: list[str] = []

        for sentence in sentences:
            # Disclaimer / limitation sentences are always counted as supported.
            if _DISCLAIMER_RE.search(sentence):
                supported_sentences.append(sentence)
                sentence_scores.append(1.0)
                continue

            words = re.findall(r"\w+", sentence.lower())
            terms = {
                _stem(w)
                for w in words
                if len(w) > 2 and w not in _STOP_WORDS
            }

            if not terms:
                # Very short or purely structural sentence — treat as supported.
                supported_sentences.append(sentence)
                sentence_scores.append(1.0)
                continue

            # Evaluate against individual chunks
            best_chunk_score = 0.0
            matched_chunks: list[str] = []
            for chunk_id, c_stems in chunk_stems.items():
                overlap = terms & c_stems
                chunk_score = len(overlap) / len(terms)
                if chunk_score > best_chunk_score:
                    best_chunk_score = chunk_score
                # Collect any chunk that meaningfully overlaps
                if chunk_score >= 0.25 or len(overlap) >= 2:
                    matched_chunks.append(chunk_id)

            # Pool overlap is diagnostic evidence only. It must not be used to
            # manufacture support for a claim that no single chunk documents.
            pool_overlap = terms & pool_stems
            pool_score = len(pool_overlap) / len(terms)
            sentence_score = best_chunk_score
            sentence_scores.append(sentence_score)

            sentence_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", sentence))
            exact_number_chunk_support = False
            if sentence_numbers:
                exact_number_chunk_support = any(
                    sentence_numbers.issubset(
                        set(re.findall(r"\b\d+(?:\.\d+)?\b", item.content or ""))
                    )
                    and len(terms & chunk_stems[item.chunk_id]) / len(terms) >= 0.50
                    for item in evidence
                )

            is_supported = (
                best_chunk_score >= 0.75
                or (len(terms) <= 3 and best_chunk_score >= 0.33)
                or exact_number_chunk_support
            )

            if is_supported:
                supported_sentences.append(sentence)
                supported_chunk_ids.update(matched_chunks)
            else:
                unsupported_sentences.append(sentence)

        # ── Aggregate verdict ──────────────────────────────────────────────────
        avg_score = sum(sentence_scores) / len(sentence_scores) if sentence_scores else 0.0
        supported_ratio = len(supported_sentences) / len(sentences) if sentences else 0.0

        if not unsupported_sentences or supported_ratio >= 0.65:
            status = "SUPPORTED"
        elif supported_chunk_ids:
            status = "PARTIALLY_SUPPORTED"
        else:
            status = "UNSUPPORTED"

        return GroundednessResult(
            verification_status=status,
            score=round(avg_score, 2),
            reason=(
                f"{len(supported_sentences)} of {len(sentences)} answer sentences "
                f"grounded in retrieved evidence; {len(unsupported_sentences)} "
                "lack direct support."
            ),
            supported_chunk_ids=sorted(supported_chunk_ids),
            supported_sentences=supported_sentences,
        )
