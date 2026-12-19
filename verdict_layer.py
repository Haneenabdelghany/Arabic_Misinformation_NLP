"""verdict_layer.py - turn the agentic report into one factual verdict.

Drop this file in the project root, next to ``multi_agent_contracts.py``.

What it is
----------
A pure function over the dict that ``build_agentic_report(state, corpus)``
already returns. No model loading, no network, no GPU, no file I/O. The same
report always produces the same decision, so it can be unit-tested on a laptop
(see ``test_verdict_layer.py``).

What it is not
--------------
It is not a factual-truth classifier. It aggregates the two model signals the
repo already produces - AraStance stance scores and the frozen NLI
entailment/contradiction scores - over the evidence the supervisor retrieved,
and it abstains when those signals do not agree strongly enough. The repo's own
rule still holds, from ``docs/research_workflows.md``: "Stance is not factual
truth: agreement does not prove a claim; disagreement does not disprove it."
Every decision carries that limit in ``interpretation_limit``.

The rule, in full
-----------------
All constants live in ``DEFAULT_CONFIG``; all arithmetic is echoed back in the
returned ``rule`` block, so nothing is hidden.

1. Considered evidence = items in ``report["5_retrieved_evidence"]`` (both
   ``internal_corpus`` and ``online_web``) that were passed to the analysis
   engine (``passed_to_haneen`` is true) and that carry a stance prediction
   and/or an assessed NLI output. Nothing else is read.

2. Each item gets a signed direction in [-1, +1]:

       stance_term = P(Agree) - P(Disagree)           None if no stance scores
       nli_term    = P(entailment) - P(contradiction) None unless the NLI status
                                                      is ASSESSED_TEXT_RELATION
       direction   = weighted mean of the terms present, weights
                     STANCE_WEIGHT and NLI_WEIGHT renormalised over the sources
                     that exist for that item

   ``Discuss`` and ``Unrelated`` stance, and ``neutral`` NLI, contribute 0 to
   their term by construction: they carry neither support nor refutation.

3. Votes: direction >= +DEAD_ZONE is a support vote, <= -DEAD_ZONE a refute
   vote, anything between is neutral and does not vote.

4. net = mean direction over the considered items.

5. Precedence, in this order:
     a. fewer than MIN_ITEMS analysed items            -> EVIDENCE_TOO_THIN
     b. SUPPORTED when net >= +TAU, support votes >= MIN_VOTES and support
        votes >= DOMINANCE * refute votes
     c. REFUTED symmetrically
     d. votes on both sides but neither decisive       -> CONFLICTING_EVIDENCE
     e. |net| < TAU                                    -> WEAK_DIRECTION
     f. anything else                                  -> NOT_ENOUGH_AGREEMENT
   Every abstain path returns the same shape, with a reason code and a short
text explaining which condition failed.

6. Confidence exists only for a decided verdict:

       margin     = (|net| - TAU) / (1 - TAU)                 clipped to [0,1]
       agreement  = (winning votes - losing votes) / winning votes
       confidence = 0.5 + 0.5 * margin * agreement            in [0.5, 1.0]

   It is a margin score, not a calibrated probability. ``confidence_kind``
   says so, and ``eval_arafacts.py`` can bin it against real labels.

Label vocabulary
----------------
SUPPORTED / REFUTED / INSUFFICIENT. The repo's own label space for factual
verification (``HANEEN_HUMAN_REVIEW_GUIDELINES.md``) calls the third value
INSUFFICIENT_EVIDENCE; ``REPO_LABEL_EQUIVALENT`` records that mapping so a
consumer that speaks the repo's vocabulary is not surprised.

Author: built as a patch, not merged. Read APPLY.md before applying.
"""

from __future__ import annotations

import copy
import json
import sys

__all__ = [
    "DEFAULT_CONFIG",
    "REPO_LABEL_EQUIVALENT",
    "decide_verdict",
    "attach_verdict",
]

try:  # the repo's own contracts, when this file sits in the project root
    from multi_agent_contracts import Citation, Span  # noqa: F401

    CONTRACTS_AVAILABLE = True
except Exception:  # pragma: no cover - only when the file is used standalone
    CONTRACTS_AVAILABLE = False


REPO_LABEL_EQUIVALENT = {
    "SUPPORTED": "SUPPORTED",
    "REFUTED": "REFUTED",
    "INSUFFICIENT": "INSUFFICIENT_EVIDENCE",
}

STANCE_LABELS = ("Agree", "Disagree", "Discuss", "Unrelated")

DEFAULT_CONFIG = {
    # Weight of the learned stance term inside one item's direction.
    "STANCE_WEIGHT": 0.5,
    # Weight of the NLI term inside one item's direction.
    "NLI_WEIGHT": 0.5,
    # |direction| below this is neutral: it does not vote either way.
    "DEAD_ZONE": 0.15,
    # Required mean direction before a verdict can be issued.
    "TAU": 0.25,
    # Minimum number of analysed items before a verdict can be issued.
    "MIN_ITEMS": 2,
    # Minimum number of votes on the winning side.
    "MIN_VOTES": 2,
    # Winning votes must exceed losing votes by this factor.
    "DOMINANCE": 2.0,
    # Characters of each passage kept in the evidence list (the report keeps
    # the full excerpt; this only shortens the verdict's own copy).
    "EXCERPT_CHARS": 400,
}


# --------------------------------------------------------------------------
# reading the report
# --------------------------------------------------------------------------

def _as_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):  # NaN/inf
        return None
    return number


def _lower_map(mapping):
    if not isinstance(mapping, dict):
        return {}
    out = {}
    for key, value in mapping.items():
        if isinstance(key, str):
            out[key.strip().casefold()] = _as_float(value)
    return out


def stance_scores(item):
    """Return {'Agree': p, 'Disagree': p, ...} from either report shape, or None.

    Internal items carry ``stance_prediction`` = {'label', 'scores', 'checkpoint'}.
    Online items carry whatever the analysis engine stored under ``stance``.
    Both are accepted; anything that does not look like four stance scores is
    rejected rather than guessed at.
    """
    raw = item.get("stance_prediction")
    if raw is None:
        raw = item.get("stance")
    if raw is None:
        return None
    scores = raw.get("scores") if isinstance(raw, dict) and "scores" in raw else raw
    lowered = _lower_map(scores)
    if not lowered:
        return None
    resolved = {}
    for label in STANCE_LABELS:
        value = lowered.get(label.casefold())
        if value is None:
            return None
        resolved[label] = value
    total = sum(resolved.values())
    if total <= 0:
        return None
    # Scores are softmax outputs in the repo; if a caller hands over raw logits
    # we refuse rather than silently rescale them.
    if any(value < 0 or value > 1 for value in resolved.values()):
        return None
    return resolved


def nli_terms(item):
    """Return (entailment, contradiction) from an assessed NLI output, or None."""
    output = item.get("nli_output")
    if not isinstance(output, dict):
        return None
    if output.get("status") != "ASSESSED_TEXT_RELATION":
        return None
    scores = _lower_map(output.get("scores"))
    entailment = scores.get("entailment")
    contradiction = scores.get("contradiction")
    if entailment is None or contradiction is None:
        return None
    return entailment, contradiction


def evidence_ref(item):
    if item.get("origin") == "ONLINE_WEB" or item.get("evidence_id"):
        return item.get("evidence_id") or item.get("url")
    return item.get("passage_id") or item.get("document_id")


def _citation_for(item):
    """A Citation-shaped dict, but only when the report actually carries a span.

    Internal AraStance items have no span in the report (only an excerpt), so
    they get no citation rather than an invented one. When the repo's contracts
    module is importable the candidate is built through ``Citation``/``Span``
    and dropped if the contract rejects it, so the shape is verified rather
    than assumed.
    """
    span = item.get("passage_span")
    if not isinstance(span, (list, tuple)) or len(span) != 2:
        return None
    try:
        start, end = int(span[0]), int(span[1])
    except (TypeError, ValueError):
        return None
    if not 0 <= start < end:
        return None
    quote = item.get("passage_text") or item.get("excerpt") or ""
    document_id = item.get("evidence_id") or item.get("document_id") or ""
    passage_id = item.get("evidence_id") or item.get("passage_id") or ""
    citation = {
        "document_id": document_id,
        "passage_id": passage_id,
        "span": [start, end],
        "quote": quote,
        "contract_validated": False,
    }
    if CONTRACTS_AVAILABLE:
        try:
            Citation(document_id=document_id, passage_id=passage_id,
                     span=Span(start=start, end=end), quote=quote)
        except Exception:
            return None
        citation["contract_validated"] = True
    return citation


# --------------------------------------------------------------------------
# the decision
# --------------------------------------------------------------------------

def _direction(stance, nli, config):
    """Weighted mean of the terms that exist, with the weights renormalised."""
    terms = []
    if stance is not None:
        terms.append((stance["Agree"] - stance["Disagree"], config["STANCE_WEIGHT"]))
    if nli is not None:
        terms.append((nli[0] - nli[1], config["NLI_WEIGHT"]))
    if not terms:
        return None, []
    weight_sum = sum(weight for _, weight in terms)
    if weight_sum <= 0:
        return None, []
    value = sum(term * weight for term, weight in terms) / weight_sum
    sources = []
    if stance is not None:
        sources.append("STANCE")
    if nli is not None:
        sources.append("NLI")
    return max(-1.0, min(1.0, value)), sources


def decide_verdict(report, config=None):
    """Return the verdict decision for one agentic report dict.

    ``report`` is the dict from ``build_agentic_report`` (or a JSON round trip of
    it). ``config`` overrides individual keys of ``DEFAULT_CONFIG``.
    """
    cfg = dict(DEFAULT_CONFIG)
    if config:
        unknown = set(config) - set(cfg)
        if unknown:
            raise KeyError("unknown config keys: %s" % sorted(unknown))
        cfg.update(config)

    if not isinstance(report, dict):
        raise TypeError("report must be a dict, got %r" % type(report).__name__)

    section5 = report.get("5_retrieved_evidence") or {}
    items = list(section5.get("internal_corpus") or []) + list(section5.get("online_web") or [])

    considered = []
    missing = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("passed_to_haneen") is not True:
            missing.append({"id": evidence_ref(item), "why": "NOT_PASSED_TO_ANALYSIS"})
            continue
        stance = stance_scores(item)
        nli = nli_terms(item)
        direction, sources = _direction(stance, nli, cfg)
        if direction is None:
            missing.append({"id": evidence_ref(item), "why": "NO_USABLE_MODEL_SCORES"})
            continue
        considered.append(
            {
                "id": evidence_ref(item),
                "origin": item.get("origin"),
                "url": item.get("url") or item.get("final_url"),
                "sources": sources,
                "stance_label": (item.get("stance_prediction") or item.get("stance") or {}).get("label")
                if isinstance(item.get("stance_prediction") or item.get("stance"), dict)
                else None,
                "stance_scores": stance,
                "nli_scores": {"entailment": nli[0], "contradiction": nli[1]} if nli else None,
                "direction": round(direction, 6),
                "excerpt": (item.get("passage_text") or item.get("excerpt") or "")[: cfg["EXCERPT_CHARS"]],
                "_item": item,
            }
        )

    support_votes = sum(1 for row in considered if row["direction"] >= cfg["DEAD_ZONE"])
    refute_votes = sum(1 for row in considered if row["direction"] <= -cfg["DEAD_ZONE"])
    neutral_votes = len(considered) - support_votes - refute_votes
    net = round(sum(row["direction"] for row in considered) / len(considered), 6) if considered else 0.0

    def abstain(code, text):
        return {
            "factual_verdict": "INSUFFICIENT",
            "repo_label_equivalent": REPO_LABEL_EQUIVALENT["INSUFFICIENT"],
            "abstained": True,
            "abstention_reason": {"code": code, "text": text},
            "confidence": None,
            "confidence_kind": "NOT_APPLICABLE_ABSTAINED",
        }

    if len(considered) < cfg["MIN_ITEMS"]:
        decision = abstain(
            "EVIDENCE_TOO_THIN",
            "%d analysed item(s), %d required" % (len(considered), cfg["MIN_ITEMS"]),
        )
    elif (
        net >= cfg["TAU"]
        and support_votes >= cfg["MIN_VOTES"]
        and support_votes >= cfg["DOMINANCE"] * refute_votes
    ):
        decision = {
            "factual_verdict": "SUPPORTED",
            "repo_label_equivalent": REPO_LABEL_EQUIVALENT["SUPPORTED"],
            "abstained": False,
            "abstention_reason": None,
        }
    elif (
        net <= -cfg["TAU"]
        and refute_votes >= cfg["MIN_VOTES"]
        and refute_votes >= cfg["DOMINANCE"] * support_votes
    ):
        decision = {
            "factual_verdict": "REFUTED",
            "repo_label_equivalent": REPO_LABEL_EQUIVALENT["REFUTED"],
            "abstained": False,
            "abstention_reason": None,
        }
    elif support_votes >= 1 and refute_votes >= 1:
        decision = abstain(
            "CONFLICTING_EVIDENCE",
            "%d supporting and %d refuting items, neither side decisive"
            % (support_votes, refute_votes),
        )
    elif abs(net) < cfg["TAU"]:
        decision = abstain("WEAK_DIRECTION", "mean direction %.3f below TAU %.2f" % (net, cfg["TAU"]))
    else:
        decision = abstain(
            "NOT_ENOUGH_AGREEMENT",
            "%d support / %d refute votes against MIN_VOTES %d and DOMINANCE %.1f"
            % (support_votes, refute_votes, cfg["MIN_VOTES"], cfg["DOMINANCE"]),
        )

    if not decision["abstained"]:
        winning = support_votes if decision["factual_verdict"] == "SUPPORTED" else refute_votes
        losing = refute_votes if decision["factual_verdict"] == "SUPPORTED" else support_votes
        margin = max(0.0, min(1.0, (abs(net) - cfg["TAU"]) / (1.0 - cfg["TAU"])))
        agreement = (winning - losing) / winning if winning else 0.0
        decision["confidence"] = round(0.5 + 0.5 * margin * agreement, 3)
        decision["confidence_kind"] = "UNCALIBRATED_MARGIN_0.5_TO_1.0"

    citations = []
    for row in considered:
        citation = _citation_for(row["_item"])
        if citation is not None:
            citations.append(citation)

    evidence = [{k: v for k, v in row.items() if k != "_item"} for row in considered]
    urls = sorted({row["url"] for row in considered if row["url"]})

    decision.update(
        {
            "rule_version": "verdict-v1",
            "interpretation_limit": "AGGREGATED_MODEL_SIGNAL_NOT_GROUND_TRUTH",
            "considered_items": len(considered),
            "evidence": evidence,
            "citations": citations,
            "source_urls": urls,
            "inputs_missing": missing,
            "rule": {
                "thresholds": {key: cfg[key] for key in DEFAULT_CONFIG},
                "net_direction": net,
                "votes": {"support": support_votes, "refute": refute_votes, "neutral": neutral_votes},
                "arithmetic": (
                    "direction_i = weighted mean(P(Agree)-P(Disagree), P(entailment)-P(contradiction)); "
                    "net = mean(direction_i); votes use DEAD_ZONE; verdict uses TAU, MIN_VOTES, DOMINANCE; "
                    "confidence = 0.5 + 0.5*margin*agreement"
                ),
            },
            "contracts_available": CONTRACTS_AVAILABLE,
            "citation_note": (
                "Citations are emitted only for items whose report carries a passage span "
                "(online evidence). Internal AraStance items carry no span in the report, so no "
                "Citation is invented for them; their document_id/passage_id/excerpt are kept in "
                "'evidence' instead."
            ),
        }
    )
    return decision


def attach_verdict(report, config=None):
    """Return a copy of ``report`` with section 11 carrying the verdict.

    The supervisor's own abstention is preserved under ``supervisor_abstained``
    so the two kinds of abstention never overwrite each other.
    """
    decision = decide_verdict(report, config)
    out = copy.deepcopy(report)
    section = out.setdefault("11_limitations_and_abstention", {})
    # Idempotent: attaching twice must not overwrite the supervisor's own values
    # with the verdict that the first attach wrote.
    if "verdict_layer" not in section:
        section["supervisor_abstained"] = section.get("abstained")
        section["supervisor_factual_verdict"] = section.get("factual_verdict")
    section["factual_verdict"] = decision["factual_verdict"]
    section["abstained"] = decision["abstained"]
    section["confidence"] = decision["confidence"]
    section["verdict_layer"] = decision
    limitations = list(section.get("limitations") or [])
    note = (
        "The factual verdict is an aggregated stance+NLI signal over the retrieved evidence, "
        "not ground truth; see 11_limitations_and_abstention.verdict_layer.rule."
    )
    if note not in limitations:
        limitations.append(note)
    section["limitations"] = limitations
    return out


def _main(argv):
    if len(argv) != 2:
        print("usage: python verdict_layer.py REPORT.json", file=sys.stderr)
        return 2
    with open(argv[1], encoding="utf-8") as handle:
        report = json.load(handle)
    decision = decide_verdict(report)
    print(json.dumps(decision, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main(sys.argv))
