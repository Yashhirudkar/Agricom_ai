"""Strict Response Validation Layer & Explainability Audit against live ERP payloads."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.core.logging import get_logger, log_ai_event
from app.erp_engine.models import ExplainabilityTrace

logger = get_logger("agricom.ai.validator")

_FORBIDDEN_PLACEHOLDER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\[e\.g\.", re.IGNORECASE),
    re.compile(r"\[\s*(?:sample|example|placeholder|insert|tbd)\b", re.IGNORECASE),
    re.compile(r"\bi\s+cannot\s+generate\s+charts\b", re.IGNORECASE),
    re.compile(r"\b(?:lorem\s+ipsum|john\s+doe|jane\s+doe)\b", re.IGNORECASE),
)

_COUNT_CLAIM_RE = re.compile(
    r"\b(?:there\s+(?:are|is)|total(?:\s+of)?|found)\s+\*{0,2}(\d+)\*{0,2}\s+"
    r"(?:live\s+)?(?:records?|shipments?|contracts?|enquiries|leaves?|employees?|"
    r"invoices?|customers?|suppliers?|items?)\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class ValidationReport:
    passed: bool
    warnings: list[str] = field(default_factory=list)
    remediated: bool = False
    final_text: str = ""


class ErpResponseValidator:
    """Verifies AI output matches live NestJS/PostgreSQL payloads with zero hallucination."""

    def validate(
        self,
        *,
        response_text: str,
        raw_records: list[dict[str, Any]],
        reported_total: int,
        trace: ExplainabilityTrace,
        deterministic_fallback_text: str | None = None,
        allow_summary_count: bool = False,
    ) -> ValidationReport:
        warnings: list[str] = []
        text = (response_text or "").strip()

        for pat in _FORBIDDEN_PLACEHOLDER_PATTERNS:
            if pat.search(text):
                warnings.append(
                    f"Forbidden placeholder or deflection pattern matched: {pat.pattern}"
                )

        # Zero-count contradiction check: raw API had records but response claims 0 or no data
        expected_nonzero = reported_total > 0 or len(raw_records) > 0
        if (
            expected_nonzero
            and not allow_summary_count
            and re.search(
                r"\b(?:0\s+(?:executed|pending|matching)?\s*"
                r"(?:shipments?|contracts?|records?|leaves?)|"
                r"no\s+matching\s+(?:records?|shipments?|contracts?)\s+found|"
                r"no\s+live\s+erp\s+data\s+found)\b",
                text,
                re.IGNORECASE,
            )
        ):
            warnings.append(
                f"Contradicted live ERP non-zero dataset "
                f"(reported_total={reported_total}, rows={len(raw_records)})."
            )

        # Verify explicit count claims aren't wildly contradicting reported_total
        if expected_nonzero and reported_total > 0 and not allow_summary_count:
            for m in _COUNT_CLAIM_RE.finditer(text):
                claimed = int(m.group(1))
                allowed = {reported_total, len(raw_records), min(len(raw_records), 25)}
                if claimed == 0 or (
                    claimed not in allowed
                    and reported_total > 5
                    and claimed > reported_total
                ):
                    warnings.append(
                        f"Claimed count {claimed} conflicts with live ERP total={reported_total}."
                    )

        if not warnings:
            trace.validation_passed = True
            return ValidationReport(passed=True, warnings=[], remediated=False, final_text=text)

        trace.validation_warnings.extend(warnings)
        logger.warning(
            "erp_response_validation_failed",
            conversation_id=trace.conversation_id,
            intent=trace.intent,
            warnings=warnings,
            records_returned=trace.records_returned,
        )

        if deterministic_fallback_text and deterministic_fallback_text.strip():
            trace.validation_passed = True
            trace.final_response_source = "deterministic_revalidated_erp"
            return ValidationReport(
                passed=True,
                warnings=warnings,
                remediated=True,
                final_text=deterministic_fallback_text.strip(),
            )

        trace.validation_passed = False
        trace.final_response_source = "validation_failed_guard"
        return ValidationReport(
            passed=False,
            warnings=warnings,
            remediated=False,
            final_text="I found inconsistent data. Validation failed.",
        )

    @staticmethod
    def emit_trace_audit(
        trace: ExplainabilityTrace,
        *,
        company_id: int | None,
        authenticated_user: str,
    ) -> None:
        log_ai_event(
            event_name="erp.retrieval.audit",
            category="erp_audit",
            status="ok" if trace.validation_passed else "warning",
            duration_ms=trace.execution_time_ms,
            metadata={
                "company_id": company_id,
                "authenticated_user": authenticated_user,
                **trace.to_dict(),
            },
        )
