"""Read-only source, relevance-export and notebook preprocessing checks."""


import ast


from collections import Counter, defaultdict


from datetime import datetime, timezone


import hashlib


import itertools


import json


from pathlib import Path


import re
import unicodedata

from notebook_source import read_notebook_sources
from safety_policy import deny_test_access


TASKS = ("document_relevance",)
SPLITS = ("train", "validation")


REQUIRED_FIELDS = {
    "document_relevance": {"record_id", "claim", "document", "label", "label_id", "label_quality", "group_id", "split"},
}


EXPECTED_QUALITY = {
    "document_relevance": "INHERITED_DOCUMENT_RELATIONSHIP",
}


EXPECTED_MAPPINGS = {
    "document_relevance": {"UNRELATED": 0, "RELEVANT": 1},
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
    """Extract notebook preprocessing definitions without running other cells."""
    import pandas as pd

    nodes = {}
    for cell in read_notebook_sources(notebook_path):
        if cell.cell_type != "code":
            continue
        source = cell.source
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
        raise ValueError(f"Notebook preprocessing definitions not found: {missing}")
    namespace = {"pd": pd, "re": re, "unicodedata": unicodedata}
    module = ast.fix_missing_locations(ast.Module(body=[nodes[name] for name in names], type_ignores=[]))
    exec(compile(module, str(notebook_path), "exec"), namespace)
    return namespace["preprocess_arabic_text"]


def preprocessing_checks(root, records):
    preprocess = read_preprocessor(root / "Data_and_Speech_Pipeline_Reorganized.ipynb")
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
    text_fields = ["record_id", "claim", "document", "label", "label_quality", "group_id", "split"]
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
    invalid_labels = Counter(str(row.get("label")) for row in rows
                             if not isinstance(row.get("label"), str) or row["label"] not in mapping)
    wrong_ids = sum(type(row.get("label_id")) is not int or
                    not isinstance(row.get("label"), str) or
                    mapping.get(row["label"]) != row.get("label_id") for row in rows)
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
        "split_value_mismatches": sum(r.get("split") != split for r in rows),
        "label_quality_mismatches": sum(r.get("label_quality") != EXPECTED_QUALITY[task] for r in rows),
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


def run_validation(root=None, save=False):
    from haneen_phase1_extension import (
        ARAFACTS_RAW_SHA256, ARAFACTS_REPAIRED_SHA256, SOURCE_DIR, SOURCE_FILES,
    )

    root = Path(root or Path.cwd()).resolve()
    notebook_path = root / "Data_and_Speech_Pipeline_Reorganized.ipynb"
    if not notebook_path.is_file():
        raise FileNotFoundError(f"Run from the notebook project directory: {root}")
    metadata = json.loads((root / "data" / "splits" / "dataset_metadata.json").read_text(encoding="utf-8-sig"))
    manifest = json.loads((root / "data" / "processed" / "metadata" / "modeling_handoff_manifest.json").read_text(encoding="utf-8"))
    mapping_matches = {
        task: metadata.get("label_mappings", {}).get(task) == mapping
        for task, mapping in EXPECTED_MAPPINGS.items()
    }
    records, datasets, missing = {}, {}, []
    for task in TASKS:
        for split in SPLITS:
            if split == "test":
                deny_test_access("phase-one split validation")
            path = root / "data" / "splits" / f"{task}_{split}.jsonl"
            if not path.is_file():
                missing.append(path.relative_to(root).as_posix())
                continue
            rows, errors = load_jsonl(path)
            records[(task, split)] = rows
            datasets[f"{task}_{split}"] = dataset_info(task, split, rows, errors, metadata)

    def is_test_artifact(name):
        return "test" in re.split(r"[/\\._-]+", str(name).casefold())

    expected_hashes = {
        name: checksum for name, checksum in manifest["source_artifacts_sha256"].items()
        if not is_test_artifact(name)
    }
    expected_hashes.update({
        name: checksum for name, checksum in manifest["source_split_files_sha256"].items()
        if not is_test_artifact(name)
    })
    expected_hashes.update({
        name: info["sha256"] for name, info in manifest["exports"].items()
        if not is_test_artifact(name)
    })
    expected_hashes["data/raw/arafacts_original.csv"] = ARAFACTS_RAW_SHA256
    expected_hashes["data/processed/arafacts_encoding_repaired.csv"] = ARAFACTS_REPAIRED_SHA256
    for split in ("train", "validation"):
        filename, _, checksum = SOURCE_FILES[split]
        expected_hashes[(Path("data") / "raw" / filename).as_posix()] = checksum
        expected_hashes[(SOURCE_DIR / filename).as_posix()] = checksum
    files = {
        name: {"exists": (root / name).is_file(),
               "matches_sha256": (root / name).is_file() and sha256(root / name) == expected}
        for name, expected in expected_hashes.items()
    }
    integrity = bool(datasets) and all(mapping_matches.values()) and not any(
        d["malformed_json_lines"] or d["label_id_mismatches"] or d["unexpected_labels"]
        or d["split_value_mismatches"] or d["label_quality_mismatches"]
        or d["metadata_count_matches"] is False or d["conflicting_pair_labels"]
        or any(d["missing_column_rows"].values()) or any(d["invalid_or_empty_text"].values())
        or d["duplicate_record_ids"]["extra_rows"]
        or any(q["without_arabic_or_latin_letters"] or q["replacement_character"]
               or q["unexpected_control_character"] for q in d["text_quality"].values())
        for d in datasets.values()
    )
    leakage = leakage_checks(records)
    leaks = any(any(value for key, value in row.items() if key not in {"first", "second"})
                for row in leakage["all_tasks_combined"])
    preprocessing = preprocessing_checks(root, records)
    comparison = preprocessing["original_comparison"]
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "files": files, "datasets": datasets, "leakage": leakage, "preprocessing": preprocessing,
        "missing_split_exports": missing,
        "metadata_label_mappings": metadata.get("label_mappings", {}),
        "checks": {
            "split_export_completeness": "FAIL" if missing else "PASS",
            "available_export_integrity": "PASS" if integrity else "FAIL",
            "retained_artifact_fingerprints": "PASS" if all(f["matches_sha256"] for f in files.values()) else "FAIL",
            "cross_split_leakage_available_exports": "FAIL" if leaks else "PASS" if records else "UNVERIFIED",
            "preprocessing_probes": "PASS" if all(p["passed"] for p in preprocessing["probes"]) else "FAIL",
            "exported_text_idempotence": "FAIL" if any(
                value for key, value in preprocessing["idempotence"].items() if key.endswith("_changed")
            ) else "PASS" if records else "UNVERIFIED",
            "original_text_comparison": "UNVERIFIED" if not comparison["available"] else "FAIL" if any(
                comparison[key] for key in ("missing_ids", "mismatches", "duplicate_original_ids", "malformed_records")
            ) else "PASS",
            "source_or_publisher_leakage": "UNVERIFIED",
            "semantic_near_duplicate_leakage": "UNVERIFIED",
            "independent_factual_and_context_ground_truth": "UNVERIFIED",
        },
        "limitations": [
            "Relevance judgments describe query-document relationships, not passage quality or factual truth.",
            "Transformer experiments use original AraStance stance labels; NLI remains a text-pair relation.",
            "AraFacts source labels and metadata are retained for demonstrations, not remapped into project classes.",
            "Context integrity is explanatory; missing original presentation requires abstention.",
        ],
    }
    if save:
        report = root / "reports" / "haneen_phase1_validation_summary.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary
