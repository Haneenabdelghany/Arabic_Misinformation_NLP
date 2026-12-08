# Human review guidelines

## Purpose and sampling

Review each sampled source record without treating its existing source annotation as ground truth. Manifests v1–v3 are preserved as earlier samples. Manifest v4 is the current 300-record sample: 104 AraStance records from its existing training split and 196 AraFacts records whose original project split is unknown. The balanced strata combine dataset, label, provenance, evidence availability, and context category. The manifest records population sizes and per-record inclusion probabilities. It is intentionally not representative; AraFacts records must not be treated as training or held-out test data because their project split is unknown. Review records show AraFacts raw text alongside encoding-repaired text; original outlet labels are also retained separately from normalized categories.

The first-pass interface hides explicit source, relevance, and weak-label fields, which remain in the manifest for later comparison. Source text and URL paths may themselves reveal a verdict, and the manifest and earlier notebook outputs are not access-restricted; avoid inspecting labels before reviewing. Treat the outcome as a preliminary audit, not an independent final evaluation. Haneen's reviews are not independent of model development. AraFacts evidence URLs have not been fetched and its fact-check description is not necessarily the original claim presentation. Before final evaluation, create a separately sampled, group-aware held-out review set with verified split assignments and, ideally, an additional reviewer who does not see another reviewer's answers.

## Factual verification

Use the **available evidence**, not the document's stance alone.

- **SUPPORTED:** evidence sufficiently supports the material claim.
- **REFUTED:** evidence sufficiently contradicts the material claim.
- **INSUFFICIENT_EVIDENCE:** evidence is reviewable but cannot establish support or contradiction; explain what is missing.
- **NOT_ASSESSABLE:** the record is malformed, inaccessible, or cannot reasonably be reviewed.

An article agreeing with a claim is not by itself proof that the claim is true. An unrelated article does not establish that no other evidence exists. Assess the evidence's reliability, relevance, date, and scope. Provide the passage, source, or reference supporting the judgment. For AraFacts, use `INSUFFICIENT_EVIDENCE` if the supplied description and available references do not establish support or contradiction; use `NOT_ASSESSABLE` only when the record cannot reasonably be reviewed. Do not fetch URLs as though they were verified evidence.

## Stance and context integrity

- **AGREE:** the document explicitly agrees with the claim.
- **DISAGREE:** the document explicitly disagrees with the claim.
- **UNRELATED:** the document concerns a different event.
- **NOT_AVAILABLE:** stance cannot be determined or the document discusses the topic without taking a position. Explain the discussion in the notes; do not convert it to unrelated.

Context is a separate dimension:

- **FAITHFUL:** the presentation preserves the material context.
- **MISLEADING:** an identifiable omission, selection, or framing materially changes a reasonable interpretation.
- **UNCLEAR:** available presentation context is insufficient to decide.
- **NOT_ASSESSABLE:** the record itself cannot reasonably be examined.

Example: a technically true percentage presented without its essential population restriction can be **SUPPORTED** and **MISLEADING** if the missing restriction materially changes its meaning. A false claim contradicted by a document is **REFUTED**, but is **not automatically MISLEADING**: examine the original presentation and context separately. When the original presentation is unavailable, ordinarily use **UNCLEAR**, not an inferred context label.

## Evidence quality and confidence

- **STRONG:** directly relevant, reliable, and sufficiently specific evidence.
- **PARTIAL:** relevant evidence supports only part of the assessment or leaves an important gap.
- **WEAK:** evidence is indirect, unreliable, or too ambiguous.
- **NONE:** no usable evidence is available.
- **HIGH**, **MEDIUM**, or **LOW** confidence describes the reviewer's certainty, not the source label.

Record review notes, evidence passages or references, missing information, and an optional reviewer-supplied error category. Do not invent a source or evidence. Enter `-` for an explicitly empty text field.

## Notebook workflow

Run the Haneen validation cell and then the extension preparation/export cell from the project directory. These notebook cells contain the implementation; the `.py` files are older helper/test copies, not runtime dependencies, and do not implement this blinded review workflow. Invoke `review_next("your_reviewer_id")` in a notebook cell for one record. Enter values explicitly; no human label is copied from source labels. Enter `:save` at any annotation prompt or interrupt input to leave an incremental draft. After answering all fields, enter `:submit` to confirm submission, or `:save` to retain the complete draft. Rerun with the same reviewer ID to resume; when several drafts exist, select one by number or record ID, or use `:cancel` to stop without changes. `review_next("your_reviewer_id", record_id="...")` selects a pending draft, or an unreviewed record when no draft is pending. Finish pending drafts before opening new records. The deterministic queue interleaves datasets without resampling or changing the manifest. Each submitted record is appended once per reviewer to `data/annotations/haneen_human_review.jsonl`; drafts are kept separately in `haneen_review_progress.json`.

The interface permits a second reviewer to review the same manifest without showing the first reviewer's answers. A reviewer must use a distinct identifier. `review_quality()` summarizes existing human reviews; no class metrics are published until at least ten unique records have been reviewed. Agreement and per-class precision, recall, and F1 compare weak predictions with human factual labels only where both are available and the human label is assessable. AraFacts source labels are not treated as project weak factual predictions, so those rows are excluded from weak-label agreement. Other excluded rows are reported. Cohen's kappa is computed only for reviewers with shared records and is undefined when its denominator is zero. Use the explicit `correct_review(...)` notebook function to correct a submitted annotation; it preserves the replaced version in `haneen_human_review_audit.jsonl`. Small or biased samples do not establish population performance.
