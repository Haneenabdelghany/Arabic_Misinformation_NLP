"""Generate structured and Markdown reports from an Agent result."""

from __future__ import annotations

import json
from typing import Iterable, Mapping


VERDICT_LABELS = (
    "SUPPORTED",
    "REFUTED",
    "MISLEADING_CONTEXT",
    "INSUFFICIENT_EVIDENCE",
)


def build_report(
    *,
    claim: str,
    input_type: str,
    transcribed_text: str | None = None,
    language: str | None = None,
    verdict: str,
    explanation: str,
    evidence: Iterable[Mapping] = (),
    evidence_sufficiency: str = "INSUFFICIENT",
    conflicting_evidence: bool = False,
    missing_context: str | None = None,
    retrieval_failures: Iterable[str] = (),
    unavailable_components: Iterable[str] = (),
    abstention_reason: str | None = None,
    processing_summary: Iterable[Mapping] = (),
    retrieval_metadata: Mapping | None = None,
) -> dict:
    if input_type not in {"text", "audio"}:
        raise ValueError("input_type must be 'text' or 'audio'")
    if verdict not in VERDICT_LABELS:
        raise ValueError(f"Unsupported verdict: {verdict}")
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("claim must be a non-empty string")

    evidence_rows = []
    for row in evidence:
        evidence_rows.append({
            "source_name": row.get("source_name"),
            "source_url": row.get("source_url") or row.get("url"),
            "source_identifier": row.get("source_identifier") or row.get("source_id"),
            "passage": row.get("passage") or row.get("text") or "",
            "semantic_similarity": row.get("semantic_similarity"),
            "retrieval_rank": row.get("retrieval_rank") or row.get("rank"),
            "relationship_to_claim": row.get("relationship_to_claim"),
            "provenance": row.get("provenance") or {},
            "model_track": row.get("model_track"),
            "model_name": row.get("model_name"),
            "model_revision": row.get("model_revision"),
            "checkpoint_id": row.get("checkpoint_id"),
        })

    return {
        "claim_information": {
            "original_claim": claim,
            "detected_input_type": input_type,
            "transcribed_text": transcribed_text,
            "language": language,
        },
        "final_assessment": {
            "verdict": verdict,
            "explanation": explanation,
        },
        "explanation": {
            "text": explanation,
        },
        "evidence_sources": evidence_rows,
        "uncertainty_and_limitations": {
            "evidence_sufficiency": evidence_sufficiency,
            "conflicting_evidence": conflicting_evidence,
            "missing_context": missing_context,
            "retrieval_failures": list(retrieval_failures),
            "unavailable_components": list(unavailable_components),
            "abstention_reason": abstention_reason,
            "similarity_interpretation": "Semantic relevance only; not factual confidence.",
        },
        "processing_summary": list(processing_summary),
        "retrieval_metadata": dict(retrieval_metadata or {
            "model_track": "NOT_SELECTED",
            "model_name": None,
            "model_revision": None,
            "checkpoint_id": None,
            "retrieval_status": "NOT_RUN",
        }),
    }


def to_json(report: Mapping) -> str:
    return json.dumps(report, ensure_ascii=False, indent=2)


def to_markdown(report: Mapping) -> str:
    claim = report["claim_information"]
    assessment = report["final_assessment"]
    limitations = report["uncertainty_and_limitations"]

    lines = [
        "# تقرير تقييم الادعاء",
        "",
        "## معلومات الادعاء",
        f"- الادعاء الأصلي: {claim['original_claim']}",
        f"- نوع الإدخال: {claim['detected_input_type']}",
    ]
    if claim["detected_input_type"] == "audio":
        lines.append(f"- النص المنقول: {claim['transcribed_text'] or 'غير متاح'}")
    if claim["language"]:
        lines.append(f"- اللغة: {claim['language']}")

    lines.extend([
        "",
        "## نموذج الاسترجاع",
        f"- المسار: {report['retrieval_metadata'].get('model_track') or 'غير محدد'}",
        f"- النموذج: {report['retrieval_metadata'].get('model_name') or 'غير متاح'}",
        f"- المراجعة/التحقق: {report['retrieval_metadata'].get('model_revision') or 'غير مثبت'}",
        f"- معرف نقطة التحقق: {report['retrieval_metadata'].get('checkpoint_id') or 'غير متاح'}",
        f"- حالة الاسترجاع: {report['retrieval_metadata'].get('retrieval_status') or 'غير متاح'}",
        "",
        "## التقييم النهائي",
        f"**{assessment['verdict']}**",
        "",
        assessment["explanation"],
        "",
        "## شرح النتيجة",
        assessment["explanation"],
        "",
        "## مصادر الأدلة",
    ])
    evidence = report["evidence_sources"]
    if not evidence:
        lines.append("لا توجد أدلة مسترجعة.")
    for index, row in enumerate(evidence, 1):
        lines.extend([
            f"### {index}. {row['source_name'] or 'مصدر غير مسمى'}",
            f"- المصدر/المعرف: {row['source_url'] or row['source_identifier'] or 'غير متاح'}",
        ])
        if row["source_url"]:
            lines[-1] = f"- الرابط: [{row['source_url']}]({row['source_url']})"
        lines.extend([
            f"- نص المقطع: {row['passage']}",
            f"- درجة الصلة الدلالية: {row['semantic_similarity']}",
            f"- رتبة الاسترجاع: {row['retrieval_rank']}",
            f"- علاقة المقطع بالادعاء: {row['relationship_to_claim'] or 'غير محددة'}",
        ])

    lines.extend([
        "",
        "## عدم اليقين والقيود",
        f"- كفاية الأدلة: {limitations['evidence_sufficiency']}",
        f"- أدلة متعارضة: {'نعم' if limitations['conflicting_evidence'] else 'لا'}",
        f"- سياق مفقود: {limitations['missing_context'] or 'غير مذكور'}",
        f"- سبب الامتناع: {limitations['abstention_reason'] or 'غير قابل للتطبيق'}",
        f"- القيود: {limitations['similarity_interpretation']}",
    ])
    failures = limitations["retrieval_failures"]
    unavailable = limitations["unavailable_components"]
    if failures:
        lines.append("- إخفاقات الاسترجاع: " + "، ".join(str(item) for item in failures))
    if unavailable:
        lines.append("- مكونات غير متاحة: " + "، ".join(str(item) for item in unavailable))

    lines.extend(["", "## ملخص المعالجة"])
    for stage in report["processing_summary"]:
        lines.append(
            f"- {stage.get('stage')}: {stage.get('status')}"
            + (f" — {stage['detail']}" if stage.get("detail") else "")
        )
    return "\n".join(lines) + "\n"
