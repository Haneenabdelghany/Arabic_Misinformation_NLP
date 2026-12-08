"""Read-only validation of the exported datasets used by the Phase 1 notebook."""

import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import re
import unicodedata


TASKS = ("claim_credibility", "document_relevance", "document_verification")
SPLITS = ("train", "validation", "test")
VERIFICATION_LABELS = {"SUPPORTED", "REFUTED", "INSUFFICIENT_EVIDENCE"}
REQUIRED_FIELDS = {
    "claim_credibility": {"record_id", "claim", "label", "label_id", "label_quality", "group_id", "split"},
    "document_relevance": {"record_id", "claim", "document", "label", "label_id", "label_quality", "group_id", "split"},
    "document_verification": {"record_id", "claim", "document", "label", "label_id", "global_label_id", "label_quality", "evidence_scope", "group_id", "split"},
}
EXPECTED_QUALITY = {
    "claim_credibility": "INHERITED_CREDIBILITY",
    "document_relevance": "INHERITED_DOCUMENT_RELATIONSHIP",
    "document_verification": "WEAK_DOCUMENT_SUPERVISION",
}
EXPECTED_MAPPINGS = {
    "claim_credibility": {"SUPPORTED": 0, "REFUTED": 1},
    "document_relevance": {"UNRELATED": 0, "RELEVANT": 1},
    "document_verification": {"SUPPORTED": 0, "REFUTED": 1, "INSUFFICIENT_EVIDENCE": 2},
    "project_global_labels": {"SUPPORTED": 0, "REFUTED": 1, "MISLEADING_CONTEXT": 2, "INSUFFICIENT_EVIDENCE": 3},
}


def valid_text(value):
    return isinstance(value, str) and bool(value.strip()) and value.strip().casefold() not in {
        "nan", "none", "null", "n/a", "na", "[]", "()", "{}"
    }


def text_key(value):
    if not valid_text(value):
        return None
    value = unicodedata.normalize("NFKC", value)
    value = re.sub(r"[\u064B-\u065F\u0670]", "", value)
    return re.sub(r"\s+", " ", value).strip().casefold() or None


def contains_language_letter(text):
    return any(
        char.isalpha() and (
            "ARABIC" in unicodedata.name(char, "")
            or "LATIN" in unicodedata.name(char, "")
        )
        for char in text
    )


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path):
    records, errors = [], []
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                text = line.decode("utf-8-sig" if line_number == 1 else "utf-8")
                value = json.loads(text)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                errors.append({"line": line_number, "error": str(exc)})
                continue
            if not isinstance(value, dict):
                errors.append({"line": line_number, "error": "Expected a JSON object"})
            else:
                records.append(value)
    return records, errors


def duplicate_count(values):
    counts = Counter(value for value in values if value is not None)
    return {
        "duplicate_groups": sum(count > 1 for count in counts.values()),
        "extra_rows": sum(count - 1 for count in counts.values() if count > 1),
    }


def read_preprocessor(notebook_path):
    """Extract the original function and its dependencies without running other cells."""
    import pandas as pd

    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    nodes = {}
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if "def preprocess_arabic_text" not in source and "def is_missing_value" not in source:
            continue
        tree = ast.parse(source)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in {"preprocess_arabic_text", "is_missing_value"}:
                nodes[node.name] = node
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in {
                        "missing_placeholders", "arabic_presentation_pattern", "invisible_formatting_pattern"
                    }:
                        nodes[target.id] = node
    names = ("missing_placeholders", "arabic_presentation_pattern", "invisible_formatting_pattern",
             "is_missing_value", "preprocess_arabic_text")
    missing = [name for name in names if name not in nodes]
    if missing:
        raise ValueError(f"Original preprocessing definitions not found: {missing}")
    namespace = {"pd": pd, "re": re, "unicodedata": unicodedata}
    module = ast.fix_missing_locations(ast.Module(body=[nodes[name] for name in names], type_ignores=[]))
    exec(compile(module, str(notebook_path), "exec"), namespace)
    return namespace["preprocess_arabic_text"]


def preprocessing_checks(root, records):
    preprocess = read_preprocessor(root / "Data_and_Speech_Pipeline.ipynb")
    cases = [
        ("presentation_forms", "ﺍﻟﻠﻘﺎﺡ آمن", "اللقاح آمن"),
        ("tatweel", "الـلقاح آمن", "اللقاح آمن"),
        ("whitespace", "اللقاح \n  آمن", "اللقاح آمن"),
        ("negation_and_diacritics", "اللقاح ليس آمناً", "اللقاح ليس آمناً"),
        ("punctuation_and_digits", "لا، 20%!", "لا، 20%!"),
        ("mixed_language", "شركة Pfizer", "شركة Pfizer"),
        ("missing", None, None),
    ]
    probes = []
    for name, value, expected in cases:
        actual = preprocess(value)
        probes.append({"case": name, "input": value, "expected": expected,
                       "actual": actual, "passed": actual == expected})
    exported = [r for rows in records.values() for r in rows]
    idempotence = Counter()
    for row in exported:
        for field in ("claim", "document"):
            text = row.get(field)
            if valid_text(text):
                idempotence[field + "_checked"] += 1
                if preprocess(text) != text:
                    idempotence[field + "_changed"] += 1
    original_path = root / "data" / "processed" / "standardized_candidates.jsonl"
    comparison = {"available": original_path.is_file(), "matched": 0, "missing_ids": 0,
                  "mismatches": 0, "duplicate_original_ids": 0, "malformed_records": []}
    if original_path.is_file():
        originals, errors = load_jsonl(original_path)
        comparison["malformed_records"] = errors
        lookup = {}
        for row in originals:
            identifier = row.get("record_id")
            if not valid_text(identifier):
                continue
            if identifier in lookup:
                comparison["duplicate_original_ids"] += 1
            else:
                lookup[identifier] = row
        for row in exported:
            identifier = row.get("record_id")
            original = lookup.get(identifier) if valid_text(identifier) else None
            if original is None:
                comparison["missing_ids"] += 1
                continue
            comparison["matched"] += 1
            for old, new in (("claim", "claim"), ("candidate_document", "document")):
                if new in row and (not isinstance(original.get(old), (str, type(None)))
                                   or preprocess(original.get(old)) != row[new]):
                    comparison["mismatches"] += 1
    else:
        comparison["limitation"] = "Original standardized records are absent; meaning preservation and original-to-clean comparison cannot be verified."
    return {
        "method": "Actual notebook preprocessing function extracted by AST; no earlier notebook cells executed.",
        "probes": probes,
        "idempotence": dict(idempotence),
        "original_comparison": comparison,
        "interpretation": "Presentation forms and NFC are normalized; tatweel and selected invisible controls are removed; whitespace is collapsed. Diacritics and punctuation are intentionally retained. Probes cannot prove preservation of meaning for every claim.",
    }


def dataset_info(task, split, rows, errors, metadata):
    fields = REQUIRED_FIELDS[task]
    types = {field: Counter(type(row.get(field)).__name__ for row in rows) for field in sorted(fields)}
    missing_columns = {field: sum(field not in row for row in rows) for field in sorted(fields)}
    missing_values = {field: sum(field in row and row[field] is None for row in rows) for field in sorted(fields)}
    text_fields = ["record_id", "claim", "label", "label_quality", "group_id", "split"]
    if task != "claim_credibility":
        text_fields.append("document")
    if task == "document_verification":
        text_fields.append("evidence_scope")
    invalid_text = {field: sum(not valid_text(row.get(field)) for row in rows) for field in text_fields}
    empty_text = {field: sum(isinstance(row.get(field), str) and not row[field].strip() for row in rows)
                  for field in text_fields}
    non_string_text = {field: sum(field in row and row[field] is not None and
                                  not isinstance(row[field], str) for row in rows)
                       for field in text_fields}
    text_quality = {}
    for field in ("claim", "document"):
        if field not in text_fields:
            continue
        valid = [row[field] for row in rows if valid_text(row.get(field))]
        text_quality[field] = {
            "without_arabic_or_latin_letters": sum(not contains_language_letter(text) for text in valid),
            "with_arabic_letters": sum(any(char.isalpha() and "ARABIC" in unicodedata.name(char, "")
                                           for char in text) for text in valid),
            "with_latin_letters": sum(any(char.isalpha() and "LATIN" in unicodedata.name(char, "")
                                          for char in text) for text in valid),
            "replacement_character": sum("\ufffd" in text for text in valid),
            "unexpected_control_character": sum(any(unicodedata.category(char) == "Cc" and
                                                        not char.isspace() for char in text)
                                                for text in valid),
            "remaining_tatweel": sum("\u0640" in text for text in valid),
        }
    mapping = metadata.get("label_mappings", {}).get(task, {})
    global_mapping = metadata.get("label_mappings", {}).get("project_global_labels", {})
    invalid_labels = Counter(str(row.get("label")) for row in rows
                             if not isinstance(row.get("label"), str) or row["label"] not in mapping)
    wrong_ids = sum(type(row.get("label_id")) is not int or
                    not isinstance(row.get("label"), str) or
                    mapping.get(row["label"]) != row.get("label_id") for row in rows)
    wrong_global = 0
    if task == "document_verification":
        wrong_global = sum(type(row.get("global_label_id")) is not int or
                           not isinstance(row.get("label"), str) or
                           global_mapping.get(row["label"]) != row.get("global_label_id") for row in rows)
    counts = Counter(str(row.get("label")) for row in rows)
    pairs = [(r.get("claim"), r.get("document")) for r in rows
             if valid_text(r.get("claim")) and valid_text(r.get("document"))]
    pair_labels = defaultdict(set)
    for r in rows:
        if valid_text(r.get("claim")) and valid_text(r.get("document")) and valid_text(r.get("label")):
            pair_labels[(r["claim"], r["document"])].add(r["label"])
    expected_count = next((x.get("Records") for x in metadata.get("split_summary", [])
                           if x.get("Collection") == task and x.get("Split") == split), None)
    return {
        "rows": len(rows), "metadata_expected_rows": expected_count,
        "metadata_count_matches": len(rows) == expected_count if expected_count is not None else None,
        "columns": sorted({key for row in rows for key in row}),
        "missing_column_rows": missing_columns, "null_values": missing_values,
        "invalid_or_empty_text": invalid_text, "empty_text": empty_text, "non_string_text": non_string_text,
        "field_types": {k: dict(v) for k, v in types.items()},
        "text_quality": text_quality, "malformed_json_lines": errors,
        "duplicate_record_ids": duplicate_count(r.get("record_id") if valid_text(r.get("record_id")) else None for r in rows),
        "duplicate_claims": duplicate_count(r.get("claim") if valid_text(r.get("claim")) else None for r in rows),
        "duplicate_documents": duplicate_count(r.get("document") if valid_text(r.get("document")) else None for r in rows),
        "duplicate_pairs": duplicate_count(pairs),
        "conflicting_pair_labels": sum(len(labels) > 1 for labels in pair_labels.values()),
        "label_counts": dict(sorted(counts.items())),
        "label_percentages": {key: round(count * 100 / len(rows), 2) for key, count in sorted(counts.items())} if rows else {},
        "unexpected_labels": dict(invalid_labels), "label_id_mismatches": wrong_ids,
        "global_label_id_mismatches": wrong_global,
        "split_value_mismatches": sum(r.get("split") != split for r in rows),
        "label_quality_mismatches": sum(r.get("label_quality") != EXPECTED_QUALITY[task] for r in rows),
        "evidence_scope_mismatches": sum(r.get("evidence_scope") != "SINGLE_SUPPLIED_DOCUMENT" for r in rows)
        if task == "document_verification" else None,
    }


def leakage_checks(records):
    result = {}
    for scope in (*TASKS, "all_tasks_combined"):
        selected = [(split, row) for (task, split), rows in records.items()
                    if scope == "all_tasks_combined" or task == scope for row in rows]
        split_sets = {split: defaultdict(set) for split in SPLITS}
        ids_by_key = {split: defaultdict(set) for split in SPLITS}
        for split, row in selected:
            claim, document = row.get("claim"), row.get("document")
            for name, value in (("record_id", row.get("record_id")), ("group_id", row.get("group_id")),
                                ("claim_exact", claim), ("document_exact", document),
                                ("claim_normalized", text_key(claim)), ("document_normalized", text_key(document))):
                if valid_text(value):
                    split_sets[split][name].add(value)
            if valid_text(claim) and valid_text(document):
                split_sets[split]["pair_exact"].add((claim, document))
                split_sets[split]["pair_normalized"].add((text_key(claim), text_key(document)))
                if valid_text(row.get("record_id")):
                    ids_by_key[split][(text_key(claim), text_key(document))].add(row["record_id"])
        comparisons = []
        for first, second in itertools.combinations(SPLITS, 2):
            a, b = split_sets[first], split_sets[second]
            counts = {name: len(a[name] & b[name]) for name in
                      ("record_id", "group_id", "claim_exact", "document_exact", "claim_normalized",
                       "document_normalized", "pair_exact", "pair_normalized")}
            counts["text_across_roles_normalized"] = len(
                (a["claim_normalized"] | a["document_normalized"]) &
                (b["claim_normalized"] | b["document_normalized"]))
            common_pairs = a["pair_normalized"] & b["pair_normalized"]
            counts["shared_normalized_pairs_with_different_ids"] = sum(
                bool(ids_by_key[first][key] and ids_by_key[second][key] and
                     len(ids_by_key[first][key] | ids_by_key[second][key]) > 1)
                for key in common_pairs)
            comparisons.append({"first": first, "second": second, **counts})
        result[scope] = comparisons
    return result


def relationship_checks(records):
    result = {}
    for split in SPLITS:
        relevance = records.get(("document_relevance", split), [])
        verification = records.get(("document_verification", split), [])
        lookup = defaultdict(list)
        for row in relevance:
            if valid_text(row.get("record_id")):
                lookup[row["record_id"]].append(row)
        verification_ids = {row["record_id"] for row in verification if valid_text(row.get("record_id"))}
        unmatched = ambiguous = content_mismatch = label_mismatch = group_mismatch = 0
        for row in verification:
            identifier = row.get("record_id")
            matches = lookup.get(identifier, []) if valid_text(identifier) else []
            if not matches:
                unmatched += 1
                continue
            if len(matches) != 1:
                ambiguous += 1
                continue
            other = matches[0]
            content_mismatch += (row.get("claim"), row.get("document")) != (other.get("claim"), other.get("document"))
            group_mismatch += row.get("group_id") != other.get("group_id")
            if isinstance(row.get("label"), str) and row["label"] in VERIFICATION_LABELS:
                expected = "UNRELATED" if row["label"] == "INSUFFICIENT_EVIDENCE" else "RELEVANT"
                label_mismatch += other.get("label") != expected
        result[split] = {
            "verification_rows": len(verification), "relevance_rows": len(relevance),
            "verification_without_relevance_id": unmatched, "ambiguous_relevance_ids": ambiguous,
            "claim_or_document_mismatches": content_mismatch, "group_mismatches": group_mismatch,
            "relevance_verification_mapping_mismatches": label_mismatch,
            "relevance_rows_without_verification_id": sum(
                not valid_text(r.get("record_id")) or r["record_id"] not in verification_ids for r in relevance),
        }
    return result


def run_validation(root=None, save=True):
    root = Path(root or Path.cwd()).resolve()
    metadata_path = root / "data" / "splits" / "dataset_metadata.json"
    notebook_path = root / "Data_and_Speech_Pipeline.ipynb"
    if not notebook_path.is_file():
        raise FileNotFoundError(f"Run from the project directory containing {notebook_path.name}: {root}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Required label mapping metadata is missing: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    mapping_matches = {name: metadata.get("label_mappings", {}).get(name) == mapping
                       for name, mapping in EXPECTED_MAPPINGS.items()}
    expected = [root / "data" / "splits" / f"{task}_{split}.jsonl" for task in TASKS for split in SPLITS]
    reference_paths = [
        root / "data" / "raw" / "arafacts_original.csv",
        *[root / "data" / "raw" / f"arastance_{part}.csv" for part in ("train", "valid", "test")],
        root / "data" / "processed" / "arafacts_encoding_repaired.csv",
        root / "data" / "processed" / "standardized_candidates.jsonl",
        root / "data" / "annotations" / "arastance_quality_review.jsonl",
        root / "data" / "annotations" / "verification_annotation_pilot.jsonl",
        root / "data" / "annotations" / "context_review_candidates.jsonl",
        root / "data" / "annotations" / "context_expansion_proposals.jsonl",
        root / "data" / "annotations" / "context_evaluation_candidates.csv",
        root / "results" / "current_evidence_batch.jsonl",
        root / "results" / "asr_evaluation_results.json",
        root / "audio" / "fleurs_ar_eg" / "audio_manifest.json",
    ]
    relative = lambda path: path.relative_to(root).as_posix()
    files = {relative(path): {"exists": path.is_file(), "sha256": sha256(path) if path.is_file() else None}
             for path in [notebook_path, root / "haneen_phase1_validation.py",
                          root / "data" / "DATASET_ATTRIBUTION.md", metadata_path, *expected, *reference_paths]}
    records, datasets = {}, {}
    for task in TASKS:
        for split in SPLITS:
            path = root / "data" / "splits" / f"{task}_{split}.jsonl"
            if not path.is_file():
                continue
            rows, errors = load_jsonl(path)
            records[(task, split)] = rows
            datasets[f"{task}_{split}"] = dataset_info(task, split, rows, errors, metadata)
    leakage = leakage_checks(records)
    relations = relationship_checks(records)
    preprocessing = preprocessing_checks(root, records)
    missing_splits = [relative(p) for p in expected if not p.is_file()]
    errors = not all(mapping_matches.values()) or any(
        d["malformed_json_lines"] or d["label_id_mismatches"] or d["global_label_id_mismatches"]
        or d["unexpected_labels"] or d["split_value_mismatches"] or d["label_quality_mismatches"]
        or d["metadata_count_matches"] is False or d["conflicting_pair_labels"]
        or any(d["missing_column_rows"].values()) or any(d["invalid_or_empty_text"].values())
        or any(q["without_arabic_or_latin_letters"] or q["replacement_character"] or
               q["unexpected_control_character"] for q in d["text_quality"].values())
        or d["duplicate_record_ids"]["extra_rows"]
        or (d["evidence_scope_mismatches"] or 0)
        for d in datasets.values()
    )
    leaks = any(any(value for key, value in row.items() if key not in {"first", "second"})
                for row in leakage["all_tasks_combined"])
    relation_errors = any(any(row[key] for key in (
        "verification_without_relevance_id", "ambiguous_relevance_ids", "claim_or_document_mismatches",
        "group_mismatches", "relevance_verification_mapping_mismatches")) for row in relations.values())
    verification_available = all(("document_verification", split) in records for split in SPLITS)
    labels_per_split = {split: {row["label"] for row in records.get(("document_verification", split), [])
                                if isinstance(row.get("label"), str)} for split in SPLITS}
    classes_complete = all(VERIFICATION_LABELS.issubset(labels_per_split[split]) for split in SPLITS)
    preprocessing_ok = (all(p["passed"] for p in preprocessing["probes"]) and
                        not any(value for key, value in preprocessing["idempotence"].items()
                                if key.endswith("_changed")))
    verification_clean = verification_available and classes_complete and not errors and not leaks and not relation_errors and preprocessing_ok
    readiness = {
        "Traditional NLP baselines": {
            "status": "READY WITH LIMITATIONS" if verification_clean else "NOT READY",
            "reason": "Pair-based exploratory baselines can use the available document exports only; supervision is weak, not independently verified. Claim-only export is missing." if verification_clean else "Resolve missing or failed verification, integrity, or leakage checks first."},
        "Three-class claim-evidence verification": {
            "status": "READY WITH LIMITATIONS" if verification_clean else "NOT READY",
            "reason": "All three document-scoped labels are available with supplied documents, but stance-derived labels are weak and original annotations are unavailable for verification." if verification_clean else "Resolve missing classes, files, or validation failures before experiments."},
        "AraBERT/MARBERT fine-tuning": {
            "status": "READY WITH LIMITATIONS" if verification_clean else "NOT READY",
            "reason": "The pair exports provide text and weak labels; original text, independent test labels, and model-specific tokenization/truncation validation are not established." if verification_clean else "Resolve data validation failures before model-specific preparation."},
        "Claim-only vs. claim-evidence pair experiments": {
            "status": "NOT READY" if missing_splits else "READY WITH LIMITATIONS",
            "reason": "Claim credibility split files are absent; existing verification rows also allow a claim-only ablation, but the labels remain document-scoped and the compared tasks must not be conflated." if missing_splits else "Match task populations and label definitions explicitly; document-scoped labels remain weak."},
        "Context Analysis Layer evaluation": {
            "status": "NOT READY",
            "reason": "Independent context ground truth and collected evidence have not been verified. Proposals are not supervised labels; check the file inventory for missing evaluation and annotation files."},
    }
    return_value = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(root), "files": files, "missing_split_exports": missing_splits,
        "metadata_label_mappings": metadata.get("label_mappings", {}),
        "metadata_mapping_matches_notebook": mapping_matches,
        "datasets": datasets, "relationships": relations, "leakage": leakage,
        "preprocessing": preprocessing, "readiness": readiness,
        "checks": {
            "split_export_completeness": "FAIL" if missing_splits else "PASS",
            "available_export_integrity": "FAIL" if errors else ("PASS" if datasets else "UNVERIFIED"),
            "cross_split_leakage_available_exports": "FAIL" if leaks else ("PASS" if datasets else "UNVERIFIED"),
            "cross_task_relationship_consistency": "FAIL" if relation_errors else (
                "PASS" if all((t, s) in records for t in ("document_relevance", "document_verification") for s in SPLITS) else "UNVERIFIED"),
            "preprocessing_probes": "PASS" if all(p["passed"] for p in preprocessing["probes"]) else "FAIL",
            "exported_text_idempotence": "FAIL" if not preprocessing_ok else ("PASS" if records else "UNVERIFIED"),
            "verification_classes_in_every_split": "PASS" if classes_complete else ("FAIL" if verification_available else "UNVERIFIED"),
            "metadata_label_mappings": "PASS" if all(mapping_matches.values()) else "FAIL",
            "original_text_comparison": "UNVERIFIED" if not preprocessing["original_comparison"]["available"] else (
                "FAIL" if any(preprocessing["original_comparison"][key] for key in
                    ("missing_ids", "mismatches", "duplicate_original_ids", "malformed_records")) else "PASS"),
            "source_or_publisher_leakage": "UNVERIFIED",
            "semantic_near_duplicate_leakage": "UNVERIFIED",
            "independent_pair_truth_and_context_ground_truth": "UNVERIFIED",
        },
        "limitations": [
            "Exports contain cleaned text only, not original and cleaned side-by-side; raw and standardized source files may be absent.",
            "Exported record_id links tasks; separate claim/document identifiers and source/publisher identifiers are not provided.",
            "Checking text linkage and heuristic consistency cannot establish factual correctness or independently validate source stance annotations.",
            "UNRELATED maps to INSUFFICIENT_EVIDENCE only for the supplied document, not a global lack of evidence; discuss is not mapped.",
            "Group IDs represent connected text groups, not verified publisher/source independence; semantic near-duplicates were not checked.",
            "The local three-class label ID 2 means INSUFFICIENT_EVIDENCE; project global ID 2 means MISLEADING_CONTEXT and global ID 3 means INSUFFICIENT_EVIDENCE.",
            "Context analysis is separate from factual verification; no fusion rule or independently approved context labels are inferred.",
        ],
        "leakage_recommendation": (
            "Investigate the overlapping records and connected groups, then create a separately reviewed split manifest; do not overwrite the original."
            if leaks else
            "No exact or normalized overlap was found among the available exports; reassess when missing exports and source identifiers are restored."
        ),
    }
    if save:
        report_path = root / "reports" / "haneen_phase1_validation_summary.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(return_value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return return_value


def display_report(summary):
    import pandas as pd
    from IPython.display import Markdown, display

    def show(title, rows):
        display(Markdown("### " + title))
        display(pd.DataFrame(rows))

    show("Expected files", [{"file": name, "exists": info["exists"]} for name, info in summary["files"].items()])
    show("Dataset integrity and duplicates", [
        {"dataset": name, "rows": d["rows"], "metadata rows": d["metadata_expected_rows"],
         "invalid claims": d["invalid_or_empty_text"].get("claim", 0),
         "invalid documents": d["invalid_or_empty_text"].get("document", 0),
         "duplicate claim rows": d["duplicate_claims"]["extra_rows"],
         "duplicate document rows": d["duplicate_documents"]["extra_rows"],
         "duplicate pair rows": d["duplicate_pairs"]["extra_rows"],
         "malformed": len(d["malformed_json_lines"])}
        for name, d in summary["datasets"].items()])
    show("Schema and text quality", [
        {"dataset": name, "columns": ", ".join(d["columns"]),
         "null fields": sum(d["null_values"].values()),
         "non-string text fields": sum(d["non_string_text"].values()),
         "texts without Arabic or Latin letters": sum(q["without_arabic_or_latin_letters"] for q in d["text_quality"].values()),
         "replacement characters": sum(q["replacement_character"] for q in d["text_quality"].values())}
        for name, d in summary["datasets"].items()])
    show("Label distribution", [{"dataset": name, "label": label, "count": count,
          "percent": d["label_percentages"][label]} for name, d in summary["datasets"].items()
          for label, count in d["label_counts"].items()])
    display(Markdown("**Provenance:** Document verification labels are weak mappings from AraStance stance; "
                     "relevance is derived from stance. Neither is independently verified factual pair ground truth. "
                     "The local and global numeric mappings differ; see the JSON report."))
    totals = Counter()
    for name, data in summary["datasets"].items():
        if name.startswith("document_verification_"):
            totals.update(data["label_counts"])
    if totals:
        display(Markdown("**Verification imbalance:** " + ", ".join(
            f"{label}: {count} ({count / sum(totals.values()):.1%})"
            for label, count in sorted(totals.items())) + "."))
    show("Claim-evidence links", [{"split": split, **details} for split, details in summary["relationships"].items()])
    unmatched = sum(details["relevance_rows_without_verification_id"] for details in summary["relationships"].values())
    display(Markdown("Repeated claims and documents are expected when paired with different texts; they are not "
                     f"automatically duplicate pairs. The {unmatched} relevance rows without a verification ID "
                     "must not be assigned verification labels without source review."))
    show("Cross-task leakage across available exports", summary["leakage"]["all_tasks_combined"])
    display(Markdown(summary["leakage_recommendation"]))
    show("Preprocessing probes", summary["preprocessing"]["probes"])
    show("Preprocessing coverage", [summary["preprocessing"]["idempotence"]])
    display(Markdown(summary["preprocessing"]["interpretation"]))
    if not summary["preprocessing"]["original_comparison"]["available"]:
        display(Markdown("**Unverified:** " + summary["preprocessing"]["original_comparison"]["limitation"]))
    show("Check status", [{"check": name, "status": status} for name, status in summary["checks"].items()])
    show("Task readiness", [{"task": name, **details} for name, details in summary["readiness"].items()])
    display(Markdown("**Limitations:** " + " ".join(summary["limitations"])))
    display(Markdown("Detailed fields, missing values, types, all leakage scopes and input hashes are in "
                     "`reports/haneen_phase1_validation_summary.json`."))
