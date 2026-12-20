"""eval_arafacts.py - score the verdict layer against AraFacts claim labels.

Why the metrics look the way they do
-----------------------------------
``data/splits/claim_credibility_validation.jsonl`` holds 439 rows: 415 REFUTED
and 24 SUPPORTED. A constant "REFUTED" predictor therefore scores 94.5%
accuracy on it, which is why this harness never reports bare accuracy on the
full set. What it reports instead:

* coverage              - how often the layer answers instead of abstaining
* accuracy_among_answered - accuracy over the claims it did answer
* per-class precision/recall/F1 for SUPPORTED and REFUTED (answered subset)
* macro_f1_answered     - the headline number, unweighted by class size
* macro_f1_three_way    - the same with ABSTAIN as its own outcome, so
                          abstaining cannot be hidden inside a good accuracy
* a calibration table   - confidence bin against observed accuracy, which is
                          the only honest way to read the verdict layer's
                          confidence
* the constant-predictor baseline next to all of it

The split question
------------------
The repo contradicts itself about AraFacts splits, so the harness says so
rather than picking silently:

* ``data/splits/claim_credibility_{train,validation,test}.jsonl`` exist and each
  row carries a ``split`` field.
* ``reports/haneen_label_provenance_report.json`` records
  ``claim_credibility.project_split_assignments = "UNKNOWN"``.
* ``HANEEN_HUMAN_REVIEW_GUIDELINES.md`` says AraFacts records "must not be
  treated as training or held-out test data because their project split is
  unknown".

Default: a seeded, group-aware split built from Train and Validation only.
Test access is centrally denied. ``--use-repo-split`` can score Train or
Validation for comparison; Test is not an allowed evaluation target.

Usage
-----
    python eval_arafacts.py --self-test
    python eval_arafacts.py --predictions preds.jsonl --out eval.json
    python eval_arafacts.py --provider my_provider:score_claim --limit 20 --out eval.json

``--predictions`` lines look like:
    {"record_id": "ARAFACTS_MIS_2944", "factual_verdict": "REFUTED",
     "abstained": false, "confidence": 0.71}

``--provider`` names a callable ``module:function`` that takes
``(record, context)`` and returns either a decision dict of that shape or a
full agentic report (in which case ``verdict_layer.decide_verdict`` is used).
Building a real provider needs the corpus and the GPU; that is the only part
this harness does not supply.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

from safety_policy import deny_test_access

LABELS = ("SUPPORTED", "REFUTED")
OUTCOMES = ("SUPPORTED", "REFUTED", "ABSTAIN")
DEFAULT_RATIOS = (0.70, 0.15, 0.15)
DEFAULT_SEED = 42
CONFIDENCE_BINS = ((0.50, 0.60), (0.60, 0.70), (0.70, 0.80), (0.80, 0.90), (0.90, 1.00))


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalise_label(value):
    """Map the repo's claim_credibility vocabulary onto SUPPORTED/REFUTED.

    ``data/splits/dataset_metadata.json`` records
    ``{"SUPPORTED": 0, "REFUTED": 1}`` for claim_credibility; the strings are
    used as stored, and ids are accepted as a fallback.
    """
    if value is None:
        return None
    if isinstance(value, int) or (isinstance(value, str) and value.strip().isdigit()):
        return {0: "SUPPORTED", 1: "REFUTED"}.get(int(value))
    text = str(value).strip().upper()
    if text in ("SUPPORTED", "SUPPORT", "TRUE"):
        return "SUPPORTED"
    if text in ("REFUTED", "REFUTE", "FALSE"):
        return "REFUTED"
    return None


def load_claims(data_dir, split):
    if split == "test":
        deny_test_access("AraFacts split loader")
    path = os.path.join(data_dir, "claim_credibility_%s.jsonl" % split)
    if not os.path.exists(path):
        return None, path
    rows = read_jsonl(path)
    for row in rows:
        label = normalise_label(row.get("label", row.get("label_id")))
        if label is None:
            raise ValueError("row %r has no usable label" % row.get("record_id"))
        row["_label"] = label
    return rows, path


# --------------------------------------------------------------------------
# splits
# --------------------------------------------------------------------------

def seeded_group_split(records, seed=DEFAULT_SEED, ratios=DEFAULT_RATIOS):
    """Deterministic, group-aware split.

    Groups are ``group_id`` when present, else ``record_id``. Groups are ordered
    by ``sha256(seed:group)`` so the assignment does not depend on file order,
    then cut by cumulative count into the requested ratios.
    """
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("ratios must sum to 1")
    groups = {}
    for row in records:
        key = str(row.get("group_id") or row.get("record_id"))
        groups.setdefault(key, []).append(row)
    ordered = sorted(groups, key=lambda key: hashlib.sha256(("%s:%s" % (seed, key)).encode()).hexdigest())
    total = len(records)
    train_end = int(round(total * ratios[0]))
    validation_end = train_end + int(round(total * ratios[1]))
    assignment = {}
    seen = 0
    for key in ordered:
        for row in groups[key]:
            seen += 1
            if seen <= train_end:
                assignment[row["record_id"]] = "train"
            elif seen <= validation_end:
                assignment[row["record_id"]] = "validation"
            else:
                assignment[row["record_id"]] = "test"
    return assignment, {
        "groups": len(groups),
        "groups_equal_records": len(groups) == total,
    }


def resolve_eval_set(data_dir, split="validation", seed=DEFAULT_SEED, ratios=DEFAULT_RATIOS,
                     use_repo_split=False):
    """Return (records, protocol) for the evaluation set."""
    if split == "test":
        deny_test_access("AraFacts evaluation request")
    notes = []
    per_split = {}
    for name in ("train", "validation"):
        rows, path = load_claims(data_dir, name)
        per_split[name] = rows
    present = {name: rows is not None for name, rows in per_split.items()}
    if not any(present.values()):
        raise SystemExit("no claim_credibility_*.jsonl under %s" % data_dir)

    all_rows = [row for rows in per_split.values() if rows for row in rows]
    if use_repo_split:
        if not per_split.get(split):
            raise SystemExit("split %r is not present" % split)
        records = per_split[split]
        protocol = {
            "split_source": "repo_split_files",
            "split_used": split,
            "records": len(records),
            "notes": notes,
        }
        notes.append(
            "Scored the repository's own claim_credibility_%s.jsonl. "
            "reports/haneen_label_provenance_report.json records AraFacts "
            "project_split_assignments as UNKNOWN and the human-review guidelines say "
            "AraFacts must not be used as held-out test data, so this number is for "
            "comparison, not a held-out estimate." % split
        )
    else:
        assignment, info = seeded_group_split(all_rows, seed=seed, ratios=ratios)
        records = [row for row in all_rows if assignment[row["record_id"]] == split]
        protocol = {
            "split_source": "seeded_group_split",
            "split_used": split,
            "seed": seed,
            "ratios": list(ratios),
            "records": len(records),
            "grouping": info,
            "notes": notes,
        }
        notes.append(
            "A seeded, group-aware split was built here because the repo's provenance "
            "report marks AraFacts split assignments as UNKNOWN. The existing "
            "claim_credibility_*.jsonl files do carry a split field; pass "
            "--use-repo-split to score those instead."
        )
        if info["groups_equal_records"]:
            notes.append(
                "group_id is unique per record in these files (%d groups for %d records), "
                "so the group-aware split degenerates to a record-level split. Leakage "
                "protection here is claim-level only." % (info["groups"], len(all_rows))
            )
    protocol["label_counts"] = {label: sum(1 for row in records if row["_label"] == label)
                                for label in LABELS}
    protocol["class_balance"] = {
        label: round(100.0 * count / len(records), 2) if records else None
        for label, count in protocol["label_counts"].items()
    }
    return records, protocol


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------

def _prf(true_positive, false_positive, false_negative):
    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0.0
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def metrics(pairs):
    """``pairs`` is a list of (gold_label, predicted_outcome, confidence|None)."""
    if not pairs:
        raise ValueError("no predictions to score")
    total = len(pairs)
    confusion = {gold: {pred: 0 for pred in OUTCOMES} for gold in LABELS}
    answered = 0
    correct = 0
    for gold, pred, _ in pairs:
        if gold not in LABELS:
            raise ValueError("unexpected gold label %r" % (gold,))
        if pred not in OUTCOMES:
            raise ValueError("unexpected prediction %r" % (pred,))
        confusion[gold][pred] += 1
        if pred != "ABSTAIN":
            answered += 1
            if pred == gold:
                correct += 1
    per_class = {}
    for label in LABELS:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in LABELS if other != label)
        support = sum(confusion[label].values())
        answered_gold = support - confusion[label]["ABSTAIN"]
        # recall on the answered subset: abstentions are removed from the
        # denominator, so this measures the layer where it chose to speak.
        precision, recall_answered, f1 = _prf(tp, fp, answered_gold - tp)
        per_class[label] = {
            "support": support,
            "answered": answered_gold,
            "precision_answered": round(precision, 4),
            "recall_answered": round(recall_answered, 4),
            "f1_answered": round(f1, 4),
            "recall_overall_abstain_counts_as_miss": round(tp / support, 4) if support else 0.0,
        }
    macro_f1_answered = sum(per_class[label]["f1_answered"] for label in LABELS) / len(LABELS)
    three_way = []
    for outcome in OUTCOMES:
        tp = sum(confusion[label][outcome] for label in LABELS if label == outcome)
        predicted = sum(confusion[label][outcome] for label in LABELS)
        support = sum(confusion[outcome].values()) if outcome in LABELS else 0
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        three_way.append(2 * precision * recall / (precision + recall) if (precision + recall) else 0.0)
    return {
        "records": total,
        "answered": answered,
        "abstained": total - answered,
        "coverage": round(answered / total, 4),
        "accuracy_among_answered": round(correct / answered, 4) if answered else None,
        "macro_f1_answered": round(macro_f1_answered, 4),
        "macro_f1_three_way": round(sum(three_way) / len(three_way), 4),
        "per_class": per_class,
        "confusion": confusion,
        "constant_predictor_baseline": {
            "note": "Shown for contrast only; never a result.",
            "always_REFUTED": {
                "accuracy_full_set": round(sum(1 for gold, _, _ in pairs if gold == "REFUTED") / total, 4),
                "macro_f1_answered": 0.0,
            },
        },
    }


def calibration_table(pairs, bins=CONFIDENCE_BINS):
    rows = []
    answered = [(gold, pred, conf) for gold, pred, conf in pairs if pred != "ABSTAIN"]
    for low, high in bins:
        bucket = [(gold, pred) for gold, pred, conf in answered
                  if conf is not None and low <= float(conf) < high + (1e-9 if high == 1.0 else 0)]
        correct = sum(1 for gold, pred in bucket if gold == pred)
        rows.append({
            "confidence_bin": "%.2f-%.2f" % (low, high),
            "n": len(bucket),
            "correct": correct,
            "accuracy": round(correct / len(bucket), 4) if bucket else None,
        })
    return {
        "note": "Empirical only; with 439 rows most bins will be thin.",
        "bins": rows,
    }


# --------------------------------------------------------------------------
# prediction sources
# --------------------------------------------------------------------------

def outcome_of(decision):
    """Accept a verdict decision, an agentic report, or a plain dict."""
    if not isinstance(decision, dict):
        raise TypeError("prediction must be a dict")
    if "11_limitations_and_abstention" in decision:
        from verdict_layer import decide_verdict

        decision = decide_verdict(decision)
    verdict = str(decision.get("factual_verdict", "")).strip().upper()
    abstained = decision.get("abstained")
    if verdict in ("INSUFFICIENT", "INSUFFICIENT_EVIDENCE") or abstained is True:
        return "ABSTAIN", decision.get("confidence")
    if verdict in LABELS:
        return verdict, decision.get("confidence")
    raise ValueError("unusable factual_verdict %r" % (decision.get("factual_verdict"),))


def predictions_from_file(path):
    by_id = {}
    for row in read_jsonl(path):
        outcome, confidence = outcome_of(row)
        by_id[str(row["record_id"])] = (outcome, confidence)
    return by_id


def predictions_from_provider(spec, records):
    module_name, _, function_name = spec.partition(":")
    if not function_name:
        raise SystemExit("--provider must be module:function")
    module = __import__(module_name, fromlist=["_"])
    function = getattr(module, function_name)
    by_id = {}
    for record in records:
        decision = function(record, {"split": record.get("split")})
        outcome, confidence = outcome_of(decision)
        by_id[str(record["record_id"])] = (outcome, confidence)
    return by_id


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def evaluate(records, predictions, protocol):
    pairs = []
    missing = []
    for record in records:
        record_id = str(record["record_id"])
        if record_id not in predictions:
            missing.append(record_id)
            continue
        outcome, confidence = predictions[record_id]
        pairs.append((record["_label"], outcome, confidence))
    if not pairs:
        raise SystemExit("no record in the evaluation set had a prediction")
    result = {
        "protocol": protocol,
        "metrics": metrics(pairs),
        "calibration": calibration_table(pairs),
        "missing_predictions": {"count": len(missing), "sample": missing[:10]},
    }
    return result


def _self_test():
    records = [
        {"record_id": "R1", "_label": "SUPPORTED"},
        {"record_id": "R2", "_label": "REFUTED"},
        {"record_id": "R3", "_label": "REFUTED"},
        {"record_id": "R4", "_label": "REFUTED"},
        {"record_id": "R5", "_label": "SUPPORTED"},
    ]
    predictions = {
        "R1": ("SUPPORTED", 0.81),
        "R2": ("REFUTED", 0.62),
        "R3": ("SUPPORTED", 0.55),
        "R4": ("ABSTAIN", None),
        "R5": ("ABSTAIN", None),
    }
    out = evaluate(records, predictions, {"split_source": "self_test", "records": 5})
    m = out["metrics"]
    assert m["answered"] == 3 and m["coverage"] == 0.6, m
    assert m["accuracy_among_answered"] == round(2 / 3, 4), m
    assert m["per_class"]["SUPPORTED"]["precision_answered"] == 0.5, m
    assert m["per_class"]["REFUTED"]["recall_answered"] == 0.5, m
    assert m["confusion"]["REFUTED"]["ABSTAIN"] == 1, m
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("self-test OK", file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="data/splits")
    parser.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--use-repo-split", action="store_true",
                        help="score the existing claim_credibility_*.jsonl split field")
    parser.add_argument("--predictions", help="JSONL with record_id + factual_verdict")
    parser.add_argument("--provider", help="module:function(record, context) -> decision")
    parser.add_argument("--limit", type=int, default=0, help="cap the number of records")
    parser.add_argument("--out", help="write the full result JSON here")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        _self_test()
        return 0
    if not args.predictions and not args.provider:
        parser.error("give --predictions, --provider or --self-test")

    records, protocol = resolve_eval_set(args.data_dir, args.split, seed=args.seed,
                                        use_repo_split=args.use_repo_split)
    if args.limit:
        records = records[: args.limit]
        protocol["records"] = len(records)
    predictions = (predictions_from_file(args.predictions) if args.predictions
                   else predictions_from_provider(args.provider, records))
    result = evaluate(records, predictions, protocol)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text)
        print("wrote %s" % args.out, file=sys.stderr)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
