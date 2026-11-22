"""
Regression tests for the fixed GroundednessVerificationService.

Root cause fixed: Original verifier required ≥75% per-sentence token overlap
against individual chunks. Cross-manual synthesised answers that paraphrase
terminology across chunks always scored below this threshold → UNSUPPORTED.

Fix: Stem-based, pool-aware scoring with relaxed per-sentence thresholds.
"""
from __future__ import annotations

import pytest
from app.models.retrieval import SearchResult
from app.services.generation.hallucination import GroundednessVerificationService


def _make_evidence(chunk_id: str, content: str, file_name: str = "") -> SearchResult:
    """Build a minimal SearchResult with only the fields groundedness uses."""
    return SearchResult(
        chunk_id=chunk_id,
        content=content,
        score=0.9,
        file_name=file_name or None,
    )


EVIDENCE_CHUNKS_CROSS_MANUAL = [
    _make_evidence(
        "chunk-hydro-001",
        "The hydraulic system consists of a main pump that pressurizes hydraulic fluid "
        "and distributes it to actuators. The pump output pressure is regulated by a "
        "relief valve. Flow is directed to cylinders and hydraulic motors via control valves. "
        "The system maintains pressure between 200 and 350 bar during normal operation.",
        "hydraulic-manual.pdf",
    ),
    _make_evidence(
        "chunk-mecha-001",
        "The electronic controller monitors pump pressure via pressure sensors and adjusts "
        "solenoid valve positions to regulate flow to individual actuators. The controller "
        "communicates over CAN bus with the main ECU. When pressure exceeds the threshold, "
        "the controller reduces pump displacement to prevent overload.",
        "mechatronics-manual.pdf",
    ),
]

CROSS_MANUAL_ANSWER = (
    "The hydraulic system uses a main pump to pressurize fluid, which is then distributed "
    "to actuators through control valves. The electronic controller continuously monitors "
    "pressure sensor readings and adjusts solenoid valve positions to regulate flow. "
    "When system pressure exceeds acceptable limits, the controller reduces pump displacement "
    "to protect the system from overload. These two systems work together: the hydraulic "
    "components provide force, while the electronic controller ensures precise regulation."
)

CLEARLY_HALLUCINATED_ANSWER = (
    "The pump uses quantum levitation to achieve zero-friction fluid transport. "
    "The controller employs neural-link telepathy to communicate with actuators. "
    "System pressure is maintained at exactly 999 bar using dark matter valves."
)

PARTIAL_ANSWER = (
    "The hydraulic system consists of a main pump that pressurizes hydraulic fluid "
    "and distributes it to actuators. Additionally, the system uses advanced laser "
    "guidance that is not mentioned anywhere in the retrieved documents."
)

SINGLE_CHUNK_EVIDENCE = [
    _make_evidence(
        "chunk-spec-001",
        "Torque specifications for mounting bolts: M8 bolts require 25 Nm, "
        "M10 bolts require 50 Nm, M12 bolts require 85 Nm. All torque values "
        "are for dry threads. Apply thread-locking compound for vibration-prone joints.",
        "torque-spec.pdf",
    )
]

FACTUAL_ANSWER_FROM_SINGLE_CHUNK = (
    "M8 mounting bolts must be tightened to 25 Nm, M10 bolts to 50 Nm, and "
    "M12 bolts to 85 Nm. These values apply to dry threads. For joints exposed "
    "to vibration, thread-locking compound should be applied."
)

DISCLAIMER_ANSWER = (
    "The hydraulic pump supplies pressurized fluid to the actuators. "
    "Some details about the electronic control strategy are not fully covered "
    "in the retrieved evidence and may require consulting the full manual."
)


class TestGroundednessRegressionCrossManual:
    """Cross-manual synthesis answers must pass groundedness verification."""

    def setup_method(self):
        self.svc = GroundednessVerificationService()

    def test_cross_manual_answer_is_supported(self):
        """
        REGRESSION: This exact scenario used to return UNSUPPORTED.
        A synthesised answer drawing from both hydraulic and mechatronics chunks
        must now be marked SUPPORTED or PARTIALLY_SUPPORTED (not UNSUPPORTED).
        """
        result = self.svc.verify(CROSS_MANUAL_ANSWER, EVIDENCE_CHUNKS_CROSS_MANUAL)
        assert result.verification_status in ("SUPPORTED", "PARTIALLY_SUPPORTED"), (
            f"Cross-manual synthesis answer should not be UNSUPPORTED. "
            f"Got {result.verification_status} with score {result.score:.3f}. "
            f"Supported sentences: {result.supported_sentences}"
        )

    def test_cross_manual_answer_has_positive_score(self):
        result = self.svc.verify(CROSS_MANUAL_ANSWER, EVIDENCE_CHUNKS_CROSS_MANUAL)
        assert result.score > 0.3, (
            f"Cross-manual synthesis score should be > 0.3, got {result.score:.3f}"
        )

    def test_clearly_hallucinated_answer_is_unsupported(self):
        """An answer with no overlap to evidence must still be rejected."""
        result = self.svc.verify(CLEARLY_HALLUCINATED_ANSWER, EVIDENCE_CHUNKS_CROSS_MANUAL)
        assert result.verification_status == "UNSUPPORTED", (
            f"Hallucinated answer should be UNSUPPORTED, got {result.verification_status}"
        )

    def test_factual_single_chunk_answer_is_supported(self):
        """A direct factual answer from a single chunk must be SUPPORTED."""
        result = self.svc.verify(FACTUAL_ANSWER_FROM_SINGLE_CHUNK, SINGLE_CHUNK_EVIDENCE)
        assert result.verification_status == "SUPPORTED", (
            f"Direct factual answer should be SUPPORTED, got {result.verification_status} "
            f"with score {result.score:.3f}"
        )

    def test_disclaimer_sentences_do_not_count_as_unsupported(self):
        """
        Sentences like 'Some details are not covered...' are acknowledged
        limitations and must NOT drag the answer into UNSUPPORTED territory.
        """
        result = self.svc.verify(DISCLAIMER_ANSWER, EVIDENCE_CHUNKS_CROSS_MANUAL)
        assert result.verification_status in ("SUPPORTED", "PARTIALLY_SUPPORTED"), (
            f"Disclaimer sentence should not cause UNSUPPORTED. Got {result.verification_status}"
        )

    def test_partial_answer_with_hallucination_is_not_fully_supported(self):
        """
        An answer that mixes grounded facts with invented claims must NOT be
        fully SUPPORTED — it should be PARTIALLY_SUPPORTED or UNSUPPORTED.
        """
        result = self.svc.verify(PARTIAL_ANSWER, SINGLE_CHUNK_EVIDENCE)
        # The first sentence is grounded; the second is fabricated.
        # We expect the score to reflect this mixture.
        assert result.verification_status in ("PARTIALLY_SUPPORTED", "UNSUPPORTED"), (
            f"Mixed grounded+hallucinated answer should not be SUPPORTED. "
            f"Got {result.verification_status} with score {result.score:.3f}"
        )

    def test_empty_answer_is_unsupported(self):
        result = self.svc.verify("", EVIDENCE_CHUNKS_CROSS_MANUAL)
        assert result.verification_status == "UNSUPPORTED"

    def test_no_evidence_means_unsupported(self):
        result = self.svc.verify(CROSS_MANUAL_ANSWER, [])
        assert result.verification_status == "UNSUPPORTED"

    def test_stemming_handles_morphological_variants(self):
        """
        Paraphrased forms like 'pressurized → pressurize', 'adjusts → adjust',
        'supplies → supply' must still match via stemming.
        """
        evidence = [
            _make_evidence(
                "chunk-stem-001",
                "The pump pressurizes fluid. The controller adjusts the valve. "
                "The system supplies hydraulic power to the actuators.",
                "test.pdf",
            )
        ]
        answer = (
            "Fluid is pressurized by the pump. Valve adjustment is performed by "
            "the controller. Hydraulic power supply to actuators is controlled by the system."
        )
        result = self.svc.verify(answer, evidence)
        assert result.verification_status in ("SUPPORTED", "PARTIALLY_SUPPORTED"), (
            f"Morphological variants must be matched by stemming. Got {result.verification_status}"
        )


class TestGroundednessEdgeCases:
    """Edge cases that should be handled gracefully."""

    def setup_method(self):
        self.svc = GroundednessVerificationService()

    def test_very_short_answer_one_sentence(self):
        evidence = [_make_evidence("c001", "The main pump operates at 300 bar maximum pressure.", "test.pdf")]
        answer = "The main pump maximum operating pressure is 300 bar."
        result = self.svc.verify(answer, evidence)
        assert result.verification_status in ("SUPPORTED", "PARTIALLY_SUPPORTED")

    def test_answer_with_only_numbers(self):
        evidence = [_make_evidence("c001", "Torque value is 50 Nm for M10 bolts.", "test.pdf")]
        answer = "50 Nm"
        result = self.svc.verify(answer, evidence)
        # Very short, but the number is grounded — should not raise an exception
        assert result.verification_status in ("SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED")

    def test_multiple_evidence_chunks_all_contribute(self):
        """Evidence from 3 manuals should collectively support a synthesised answer."""
        evidence = [
            _make_evidence("c001", "The hydraulic pump outputs 300 bar pressure.", "hydraulic.pdf"),
            _make_evidence("c002", "The CAN bus connects the controller to sensors.", "mechatronics.pdf"),
            _make_evidence("c003", "Maintenance intervals are every 500 operating hours.", "maintenance.pdf"),
        ]
        answer = (
            "The hydraulic pump generates 300 bar of pressure. The controller "
            "communicates via CAN bus with sensors. Maintenance must be performed "
            "every 500 operating hours."
        )
        result = self.svc.verify(answer, evidence)
        assert result.verification_status in ("SUPPORTED", "PARTIALLY_SUPPORTED"), (
            f"Evidence from 3 chunks should collectively support the answer. "
            f"Got {result.verification_status} with score {result.score:.3f}"
        )
