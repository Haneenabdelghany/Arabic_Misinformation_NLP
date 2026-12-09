"""Recovery, provenance, and opt-in human review for the Phase 1 extension."""

import ast
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import random
import tempfile

from haneen_phase1_validation import load_jsonl, read_preprocessor, sha256, text_key, valid_text


ROOT = Path(__file__).resolve().parent
REVISION = "08c220ebcca353ac76fb681fa2224aa8ce2641ef"
SOURCE_FILES = {
    "train": ("arastance_train.csv", 2848, "6517c57b701d0df9d2800b8d275ac5fcedac323798c1632322062649670c582b"),
    "validation": ("arastance_valid.csv", 569, "e4cd1b2c7ee96e3ed87810949e28d63186321075a5e7c0eff3254ab171865f67"),
    "test": ("arastance_test.csv", 646, "1f22ba28e9bb302ba8d4a61af764ee126a6c60fa77896f87bb5e590c9f11f240"),
}
LABELS = {
    "factual_label": ("SUPPORTED", "REFUTED", "INSUFFICIENT_EVIDENCE", "NOT_ASSESSABLE"),
    "stance_label": ("AGREE", "DISAGREE", "UNRELATED", "NOT_AVAILABLE"),
    "context_integrity": ("FAITHFUL", "MISLEADING", "UNCLEAR", "NOT_ASSESSABLE"),
    "evidence_quality": ("STRONG", "PARTIAL", "WEAK", "NONE"),
    "reviewer_confidence": ("HIGH", "MEDIUM", "LOW"),
}
TEXT_FIELDS = ("review_notes", "evidence_support", "missing_information", "error_category")
MAPPING = {"Agree": "SUPPORTED", "Disagree": "REFUTED", "Unrelated": "INSUFFICIENT_EVIDENCE"}
RELEVANCE = {"Agree": "RELEVANT", "Disagree": "RELEVANT", "Discuss": "RELEVANT", "Unrelated": "UNRELATED"}
SOURCE_DIR = Path("data") / "recovered" / "arastance_2022"
ARAFACTS_DIR = Path("data") / "recovered" / "arafacts_2022"
ARAFACTS_SOURCE_SHA256 = "01e06be3ca6d28124102c00f36006f00a1870e728a00dd414b5a9189cecded61"
ARAFACTS_RAW_SHA256 = "5623e8e4cdbbb187823c0ed73c3d1ee723369df70e332f8b04e58adcea2b783f"
ARAFACTS_REPAIRED_SHA256 = "f078140e0038671675e31815c6720dee5036b93dd31e729522167dc3fd019a24"
MANIFEST_PATH = Path("data") / "annotations" / "haneen_review_sampling_manifest_v4.json"
REVIEW_PATH = Path("data") / "annotations" / "haneen_human_review.jsonl"
REVIEW_AUDIT_PATH = Path("data") / "annotations" / "haneen_human_review_audit.jsonl"
PROGRESS_PATH = Path("data") / "annotations" / "haneen_review_progress.json"
LOCK_PATH = Path("data") / "annotations" / ".haneen_review.lock"


def now():
    return datetime.now(timezone.utc).isoformat()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_once(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        if path.read_bytes() != content:
            raise ValueError(f"Existing recovery artifact differs; not overwritten: {path}")


@contextmanager
def review_lock(root):
    path = root / LOCK_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"Review lock exists; check for an active session before removing {path}") from exc
    try:
        os.close(fd)
        yield
    finally:
        path.unlink()


def read_records(path):
    if not path.is_file():
        return []
    records, errors = load_jsonl(path)
    if errors:
        raise ValueError(f"Malformed records in {path}: {errors[:3]}")
    return records


def source_lookup(root):
    lookup = {}
    offset = 0
    for split, (name, expected_count, expected_hash) in SOURCE_FILES.items():
        path = root / SOURCE_DIR / name
        if not path.is_file():
            raise FileNotFoundError(f"Recovered source file missing: {path}")
        if sha256(path) != expected_hash:
            raise ValueError(f"Recovered source file has an unexpected SHA-256: {path}")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if set(reader.fieldnames or []) != {"id", "claim", "article", "stance"}:
                raise ValueError(f"Unexpected source schema: {path}")
            rows = list(reader)
        if len(rows) != expected_count:
            raise ValueError(f"Unexpected source row count: {path}")
        for index, row in enumerate(rows):
            uid = f"ARASTANCE_{split}_{row['id']}_{offset + index}"
            if uid in lookup:
                raise ValueError(f"Duplicate source identifier: {uid}")
            lookup[uid] = {
                **row, "source_split": split, "source_row_index": offset + index,
                "source_file": (SOURCE_DIR / name).as_posix(), "source_csv_row": index + 2,
            }
        offset += len(rows)
    return lookup


def arafacts_pool(root):
    path = root / ARAFACTS_DIR / "arafacts_encoding_repaired.csv"
    if not path.is_file() or sha256(path) != ARAFACTS_REPAIRED_SHA256:
        raise ValueError(f"Recovered AraFacts repaired CSV is missing or has an unexpected fingerprint: {path}")
    recovery_files = {
        root / ARAFACTS_DIR / "train-00000-of-00001-09119bcab074e0b9.parquet": ARAFACTS_SOURCE_SHA256,
        root / ARAFACTS_DIR / "arafacts_original.csv": ARAFACTS_RAW_SHA256,
    }
    for recovered, expected_hash in recovery_files.items():
        if not recovered.is_file() or sha256(recovered) != expected_hash:
            raise ValueError(f"Recovered AraFacts source artifact is missing or has an unexpected fingerprint: {recovered}")
    raw_path = root / ARAFACTS_DIR / "arafacts_original.csv"
    with raw_path.open(encoding="utf-8-sig", newline="") as stream:
        raw_rows = list(csv.DictReader(stream))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        expected = {"ClaimID", "claim", "description", "source", "date", "source_label", "normalized_label",
                    "source_category", "normalized_category", "source_url", "claim_urls", "evidence_urls", "claim_type"}
        if set(reader.fieldnames or []) != expected:
            raise ValueError(f"Unexpected AraFacts schema: {path}")
        rows = list(reader)
    if len(rows) != 6222 or len(raw_rows) != len(rows) or len({row["ClaimID"] for row in rows}) != len(rows):
        raise ValueError("Unexpected AraFacts record count or duplicate ClaimID.")
    pool = []
    for index, row in enumerate(rows):
        raw = raw_rows[index]
        if raw["ClaimID"] != row["ClaimID"]:
            raise ValueError(f"AraFacts ID/order mismatch after encoding repair at source row {index + 2}")
        raw_links = row["evidence_urls"].strip()
        if raw_links in {"", "nan"}:
            links = ()
        else:
            try:
                links = ast.literal_eval(raw_links)
            except (ValueError, SyntaxError) as exc:
                raise ValueError(f"Malformed evidence URLs for AraFacts {row['ClaimID']}") from exc
            if not isinstance(links, (tuple, list)) or not all(isinstance(link, str) for link in links):
                raise ValueError(f"Unexpected evidence URL format for AraFacts {row['ClaimID']}")
        pool.append({
            "record_id": f"ARAFACTS_{row['ClaimID']}_{index}", "group_id": None, "split": "UNKNOWN",
            "dataset": "AraFacts", "claim": row["claim"], "document": None,
            "presentation_context": row["description"] if valid_text(row["description"]) else None,
            "source": {"source_file": (ARAFACTS_DIR / path.name).as_posix(), "source_csv_row": index + 2,
                       "id": row["ClaimID"], "original_label": row["source_label"],
                       "raw_original_label": raw["source_label"], "original_claim": raw["claim"],
                       "original_description": raw["description"],
                       "normalized_label": row["normalized_label"], "fact_checker": row["source"],
                       "date": row["date"], "source_url": row["source_url"],
                       "claim_urls": row["claim_urls"], "evidence_urls": row["evidence_urls"]},
            "relevance_label": None, "weak_verification_label": None,
            "label_provenance": "INHERITED_FACT_CHECK_SOURCE_LABEL",
            "evidence_availability": "EVIDENCE_URLS_NOT_FETCHED" if links else "NO_EVIDENCE_URLS",
            "context_category": ("PARTLY_FALSE_SOURCE_LABEL_NOT_CONTEXT_JUDGMENT"
                                 if row["normalized_label"] == "Partly-false" else "NO_CONTEXT_CATEGORY"),
        })
    return pool


def verified_pool(root):
    originals = source_lookup(root)
    preprocess = read_preprocessor(root / "Data_and_Speech_Pipeline_Reorganized.ipynb")
    pool, mappings, transitions = [], [], Counter()
    input_hashes = {}
    for name, _, _ in SOURCE_FILES.values():
        path = root / SOURCE_DIR / name
        input_hashes[path.relative_to(root).as_posix()] = sha256(path)
    for split in ("train", "validation", "test"):
        paths = {task: root / "data" / "splits" / f"{task}_{split}.jsonl"
                 for task in ("document_relevance", "document_verification")}
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(f"Required export missing: {path}")
            input_hashes[path.relative_to(root).as_posix()] = sha256(path)
        relevance = read_records(paths["document_relevance"])
        verification = read_records(paths["document_verification"])
        verification_by_id = {row["record_id"]: row for row in verification}
        if len(verification_by_id) != len(verification):
            raise ValueError(f"Duplicate verification record ID in {split}")
        seen = set()
        for row in relevance:
            uid = row["record_id"]
            if uid in seen:
                raise ValueError(f"Duplicate relevance record ID: {uid}")
            seen.add(uid)
            original = originals.get(uid)
            if original is None:
                raise ValueError(f"No original source row for {uid}")
            if preprocess(original["claim"]) != row["claim"] or preprocess(original["article"]) != row["document"]:
                raise ValueError(f"Source-to-export text mismatch: {uid}")
            if RELEVANCE.get(original["stance"]) != row["label"]:
                raise ValueError(f"Unexpected source-to-relevance mapping: {uid}")
            verify = verification_by_id.get(uid)
            if verify:
                if (verify["claim"], verify["document"], verify["group_id"], verify["split"]) != (
                    row["claim"], row["document"], row["group_id"], row["split"]
                ) or MAPPING.get(original["stance"]) != verify["label"]:
                    raise ValueError(f"Unexpected source-to-verification mapping: {uid}")
            elif original["stance"] != "Discuss":
                raise ValueError(f"Unexpected unmapped stance: {uid}")
            source = {key: original[key] for key in ("source_file", "source_split", "source_row_index", "source_csv_row", "id", "stance")}
            entry = {
                "record_id": uid, "group_id": row["group_id"], "split": split,
                "dataset": "AraStance", "source": source, "claim": row["claim"], "document": row["document"],
                "relevance_label": row["label"], "weak_verification_label": verify["label"] if verify else None,
                "label_provenance": "WEAK_STANCE_MAPPING" if verify else "INHERITED_STANCE_RELEVANCE_ONLY",
                "evidence_availability": "SUPPLIED_DOCUMENT",
                "context_category": "UNAVAILABLE",
                "presentation_context": None,
            }
            pool.append(entry)
            mappings.append({key: entry[key] for key in (
                "record_id", "group_id", "split", "dataset", "source", "relevance_label",
                "weak_verification_label", "label_provenance")})
            transitions[(original["stance"], row["label"], verify["label"] if verify else "NOT_MAPPED")] += 1
        if set(verification_by_id) - seen:
            raise ValueError(f"Verification IDs without relevance rows in {split}")
    recovered = arafacts_pool(root)
    for row in recovered:
        row["source_clean_claim"] = preprocess(row["claim"])
    pool.extend(recovered)
    path = root / ARAFACTS_DIR / "arafacts_encoding_repaired.csv"
    input_hashes[path.relative_to(root).as_posix()] = sha256(path)
    for recovered in ("train-00000-of-00001-09119bcab074e0b9.parquet", "arafacts_original.csv"):
        recovered_path = root / ARAFACTS_DIR / recovered
        input_hashes[recovered_path.relative_to(root).as_posix()] = sha256(recovered_path)
    return pool, mappings, transitions, input_hashes


def notebook_proposals(root):
    notebook = json.loads((root / "Data_and_Speech_Pipeline_Reorganized.ipynb").read_text(encoding="utf-8"))
    wanted = {"batch_decisions", "context_assessments", "additional_assessments"}
    recovered = []
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if not any(name in source for name in wanted):
            continue
        for node in ast.parse(source).body:
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    value = ast.literal_eval(node.value)
                    for item in value:
                        recovered.append({"notebook_cell_index": index, "notebook_variable": target.id,
                                          "record": item, "review_history": "NOT_RECOVERED"})
    return recovered


def allocate_balanced(sizes, target):
    allocation = {name: 0 for name in sizes}
    remaining = min(target, sum(sizes.values()))
    while remaining:
        for name in sorted(sizes):
            if remaining and allocation[name] < sizes[name]:
                allocation[name] += 1
                remaining -= 1
    return allocation


def make_manifest(pool, input_hashes, target=300, seed=42):
    if target <= 0:
        raise ValueError("Sampling target must be positive.")
    eligible = [row for row in pool if (row["dataset"] == "AraStance" and row["split"] == "train")
                or (row["dataset"] == "AraFacts" and row["split"] == "UNKNOWN")]
    strata = defaultdict(list)
    for row in eligible:
        label = (row["source"]["normalized_label"] if row["dataset"] == "AraFacts"
                 else row["weak_verification_label"] or "RELEVANCE_ONLY_DISCUSS")
        key = " | ".join((row["dataset"], label, row["label_provenance"],
                          row["evidence_availability"], row["context_category"]))
        strata[key].append(row)
    sizes = {key: len(rows) for key, rows in strata.items()}
    allocation = allocate_balanced(sizes, target)
    rng = random.Random(seed)
    selected = []
    for key in sorted(strata):
        candidates = sorted(strata[key], key=lambda row: row["record_id"])
        for row in rng.sample(candidates, allocation[key]):
            selected.append({
                "record_id": row["record_id"], "split": row["split"], "group_id": row["group_id"],
                "dataset": row["dataset"], "source": row["source"], "stratum": key,
                "stratum_size": sizes[key], "stratum_selected": allocation[key],
                "inclusion_probability": allocation[key] / sizes[key],
                "existing_label": row["weak_verification_label"],
                "relevance_label": row["relevance_label"], "label_provenance": row["label_provenance"],
                "evidence_availability": row["evidence_availability"], "context_category": row["context_category"],
            })
    selected.sort(key=lambda row: row["record_id"])
    return {
        "version": 4, "target": target, "seed": seed, "selected_count": len(selected),
        "eligible_count": len(eligible), "eligible_splits": ["AraStance: train", "AraFacts: UNKNOWN"],
        "supersedes_for_new_reviews": [
            "data/annotations/haneen_review_sampling_manifest.json",
            "data/annotations/haneen_review_sampling_manifest_v2.json",
            "data/annotations/haneen_review_sampling_manifest_v3.json",
        ],
        "method": "Equal allocation across dataset, existing label, label provenance, evidence availability and source context-category strata, then simple random sampling without replacement within each stratum.",
        "representative": False,
        "limitations": "Deliberately balanced, not representative. AraStance validation/test are excluded; AraFacts project splits are unknown, so its reviewed records must not be assumed train or independent evaluation. Evidence URLs are not retrieved. Source partly-false is not a context judgment. Inclusion probabilities apply to records, not groups.",
        "strata": {key: {"population": sizes[key], "selected": allocation[key],
                         "inclusion_probability": allocation[key] / sizes[key]} for key in sorted(sizes)},
        "input_sha256": input_hashes, "selected_records": selected,
    }


def human_reviews(root, manifest):
    rows = read_records(root / REVIEW_PATH)
    eligible = {entry["record_id"]: entry for entry in manifest["selected_records"]}
    seen = set()
    for row in rows:
        identifier, reviewer = row.get("record_id"), row.get("reviewer_id")
        if identifier not in eligible or not valid_text(reviewer):
            raise ValueError("Review contains an unknown record ID or missing reviewer.")
        if (identifier, reviewer) in seen:
            raise ValueError(f"Duplicate review for {identifier} by {reviewer}")
        seen.add((identifier, reviewer))
        for field, values in LABELS.items():
            if row.get(field) not in values:
                raise ValueError(f"Invalid {field} in saved review for {identifier}")
        if any(not isinstance(row.get(field), str) for field in TEXT_FIELDS):
            raise ValueError(f"Missing text response in saved review for {identifier}")
        if (row.get("existing_weak_label") != eligible[identifier]["existing_label"] or
                row.get("label_provenance") != eligible[identifier]["label_provenance"]):
            raise ValueError(f"Saved source label or provenance differs from manifest for {identifier}")
        if not valid_text(row.get("review_timestamp")):
            raise ValueError(f"Missing review timestamp for {identifier}")
    return rows


def build_provenance(pool, transitions, proposals, input_hashes):
    rules = [
        ("Agree", "Document explicitly agrees with the claim.", "RELEVANT", "SUPPORTED"),
        ("Disagree", "Document explicitly disagrees with the claim.", "RELEVANT", "REFUTED"),
        ("Discuss", "Document discusses the event without taking a position on validity.", "RELEVANT", None),
        ("Unrelated", "Document concerns a different event, even if superficially similar.", "UNRELATED", "INSUFFICIENT_EVIDENCE"),
    ]
    arafacts = [row for row in pool if row["dataset"] == "AraFacts"]
    source_labels = Counter((row["source"]["original_label"], row["source"]["normalized_label"]) for row in arafacts)
    stance_claims = defaultdict(set)
    for row in pool:
        if row["dataset"] == "AraStance":
            stance_claims[text_key(row["claim"])].add(row["split"])
    overlaps = Counter(split for row in arafacts for split in stance_claims.get(text_key(row["source_clean_claim"]), ()))
    return {
        "generated_utc": now(),
        "source": {"dataset": "AraStance", "revision": REVISION, "license": "CC BY 4.0",
                   "dataset_card": "https://huggingface.co/datasets/strombergnlp/ara-stance",
                   "definitions": "https://ar5iv.labs.arxiv.org/html/2104.13559",
                   "annotation_type": "Human-annotated stance; dataset card describes crowdsourcing.",
                   "original_annotations_available": True, "separate_factual_human_review": False},
        "observed_mappings": [{"original_label": stance, "original_definition": definition,
                               "project_relevance_label": relevance, "project_verification_label": verification,
                               "mapping_type": "Rule-generated from inherited human stance",
                               "human_review_of_project_verification": "NOT_ESTABLISHED",
                               "records": sum(n for (s, _, _), n in transitions.items() if s == stance)}
                              for stance, definition, relevance, verification in rules],
        "observed_transition_counts": [{"source_stance": stance, "relevance": relevance,
                                         "weak_verification": verification, "records": count}
                                        for (stance, relevance, verification), count in sorted(transitions.items())],
        "record_level_mapping": "data/recovered/arastance_export_source_mapping.jsonl",
        "canonical_record_index": "data/processed/canonical_record_index.jsonl (generated by the notebook handoff cell)",
        "records_linked": sum(n for n in transitions.values()), "source_text_matches": sum(n for n in transitions.values()),
        "claim_credibility": {
            "dataset": "AraFacts", "source_revision": "a33b6be24c79b6df9b472ee1bbc57bf9a40b4917",
            "license": "CC BY-NC 4.0", "license_source": "https://gitlab.com/bigirqu/AraFacts/-/raw/master/LICENSE",
            "paper": "https://aclanthology.org/2021.wanlp-1.26/",
            "records": len(arafacts), "original_source_labels_available": True,
            "source_label_origin": "Inherited fact-checking outlet judgments; normalized categories are supplied by the dataset. The detailed original review history is not recovered.",
            "normalized_label_definitions": "Source categories False, Partly-false, True, Sarcasm and Unverifiable are retained as named; precise outlet-specific definitions and original normalization decisions were not recovered.",
            "source_to_normalized_counts": [{"original_label": original, "normalized_label": normalized, "records": count}
                                             for (original, normalized), count in sorted(source_labels.items())],
            "original_source_label_counts": dict(Counter(row["source"]["original_label"] for row in arafacts)),
            "raw_original_source_label_counts": dict(Counter(row["source"]["raw_original_label"] for row in arafacts)),
            "normalized_label_counts": dict(Counter(row["source"]["normalized_label"] for row in arafacts)),
            "missing_claims": sum(not valid_text(row["claim"]) for row in arafacts),
            "missing_fact_check_descriptions": sum(not row["presentation_context"] for row in arafacts),
            "evidence_reference_availability": dict(Counter(row["evidence_availability"] for row in arafacts)),
            "normalized_claim_overlap_with_arastance_splits": {split: overlaps[split] for split in ("train", "validation", "test")},
            "notebook_mapping": "The notebook prioritizes context indicators; only explicit supported indicators with normalized True map to SUPPORTED, and explicit refuted indicators with normalized False map to REFUTED. Other rows require review. No such project labels are reconstructed in this review sample.",
            "project_exported_records_available": False,
            "project_split_assignments": "UNKNOWN",
            "evidence": "Fact-check descriptions and URL strings are available; linked evidence documents were not retrieved or verified.",
        },
        "context": {"label_space": ["FAITHFUL", "MISLEADING", "UNCLEAR", "NOT_ASSESSABLE"],
                    "independently_approved_training_labels_available": False,
                    "notebook_proposal_definitions_recovered": len(proposals),
                    "review_history_available": False},
        "semantic_limitations": [
            "Stance is not factual truth: agreement does not prove a claim; disagreement does not disprove it.",
            "Unrelated to one supplied document does not establish that the overall evidence is insufficient.",
            "A discussed event has no automatically assigned factual verification label.",
            "Context integrity is separate from factual truth; a true claim can be misleading and a false claim is not automatically misleading.",
        ],
        "input_sha256": input_hashes,
    }


def quality_analysis(reviews, manifest, minimum=10):
    by_reviewer = defaultdict(list)
    selected = {row["record_id"]: row for row in manifest["selected_records"]}
    for row in reviews:
        by_reviewer[row["reviewer_id"]].append(row)
    report = {
        "status": "SUFFICIENT_FOR_DESCRIPTIVE_REPORT" if len({r["record_id"] for r in reviews}) >= minimum else "INSUFFICIENT_REVIEWS",
        "minimum_unique_records_for_report": minimum, "review_count": len(reviews),
        "unique_reviewed_records": len({r["record_id"] for r in reviews}),
        "reviewer_count": len(by_reviewer),
        "sampling_warning": "Balanced sample; AraStance is train-only and AraFacts project splits are unknown. Estimates are not population-representative.",
        "independence_warning": "A developer's review is not an independent final evaluation; use a held-out review set or a separate reviewer.",
        "reviewers": {}, "inter_annotator_agreement": [],
    }
    if report["unique_reviewed_records"] < minimum:
        return report
    classes = ("SUPPORTED", "REFUTED", "INSUFFICIENT_EVIDENCE")
    for reviewer, rows in sorted(by_reviewer.items()):
        confusion = {actual: {predicted: 0 for predicted in classes} for actual in classes}
        comparable = 0
        for row in rows:
            weak = selected[row["record_id"]]["existing_label"]
            if row["factual_label"] in classes and weak in classes:
                confusion[row["factual_label"]][weak] += 1
                comparable += 1
        metrics = {}
        for label in classes:
            tp = confusion[label][label]
            predicted = sum(confusion[actual][label] for actual in classes)
            actual = sum(confusion[label].values())
            precision = tp / predicted if predicted else None
            recall = tp / actual if actual else None
            f1 = 2 * tp / (predicted + actual) if predicted + actual else None
            metrics[label] = {"precision": precision, "recall": recall, "f1": f1, "support": actual}
        report["reviewers"][reviewer] = {
            "reviews": len(rows),
            "human_factual_distribution": dict(Counter(r.get("factual_label", "NOT_ASSESSABLE") for r in rows)),
            "human_stance_distribution": dict(Counter(r.get("stance_label", "NOT_AVAILABLE") for r in rows)),
            "context_distribution": dict(Counter(r.get("context_integrity", "NOT_ASSESSABLE") for r in rows)),
            "evidence_quality_distribution": dict(Counter(r.get("evidence_quality", "NONE") for r in rows)),
            "confidence_distribution": dict(Counter(r.get("reviewer_confidence", "LOW") for r in rows)),
            "error_categories_recorded_by_reviewer": dict(Counter(r["error_category"] for r in rows if r.get("error_category"))),
            "comparable_weak_label_count": comparable,
            "excluded_not_assessable_or_without_weak_label": len(rows) - comparable,
            "weak_label_agreement": sum(confusion[label][label] for label in classes) / comparable if comparable else None,
            "confusion_rows_human_columns_weak": confusion, "per_class": metrics,
        }
    reviewer_names = sorted(by_reviewer)
    for i, first in enumerate(reviewer_names):
        for second in reviewer_names[i + 1:]:
            a = {r["record_id"]: r["factual_label"] for r in by_reviewer[first]}
            b = {r["record_id"]: r["factual_label"] for r in by_reviewer[second]}
            common = sorted(a.keys() & b.keys())
            observed = sum(a[x] == b[x] for x in common) / len(common) if common else None
            expected = (sum(sum(a[x] == label for x in common) * sum(b[x] == label for x in common)
                            for label in LABELS["factual_label"]) / len(common) ** 2) if common else None
            kappa = (observed - expected) / (1 - expected) if common and expected < 1 else None
            report["inter_annotator_agreement"].append({
                "reviewers": [first, second], "shared_records": len(common),
                "factual_observed_agreement": observed, "cohens_kappa": kappa,
                "note": "Kappa is undefined without shared records or when expected agreement is 1." if kappa is None else None,
            })
    return report


def update_summary(root, manifest, reviews, proposals):
    path = root / "reports" / "haneen_phase1_validation_summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"Phase 1 baseline is missing: {path}")
    baseline = json.loads(path.read_text(encoding="utf-8"))
    quality = quality_analysis(reviews, manifest)
    baseline["phase1_extension"] = {
        "updated_utc": now(),
        "baseline_note": "All original Phase 1 fields above are retained as the historical baseline; this section is the current extension.",
        "recovered_and_verified": {"arastance_raw_csv_files": 3, "source_rows": 4063,
                                   "exported_records_linked": 2258, "source_text_mismatches": 0,
                                   "arafacts_parquet_rows": 6222},
        "reconstructed": {"arafacts_original_csv_rows": 6222, "arafacts_encoding_repaired_csv_rows": 6222,
                          "arafacts_csvs_match_notebook_sha256": True,
                          "record_level_source_mappings": 2258, "notebook_proposal_definitions": len(proposals)},
        "missing": ["claim credibility split files and assignments", "full project standardized dataset",
                    "complete annotation files and review history", "independent context ground truth"],
        "human_review": {"sampled": len(manifest["selected_records"]),
                         "sampled_by_dataset": dict(Counter(r["dataset"] for r in manifest["selected_records"])),
                         "manifest": MANIFEST_PATH.as_posix(),
                         "reviewed_records": len({r["record_id"] for r in reviews}),
                         "review_count": len(reviews), "reviewer_count": len({r["reviewer_id"] for r in reviews}),
                         "remaining_unique_records": max(0, len(manifest["selected_records"]) -
                                                         len({r["record_id"] for r in reviews})),
                         "independent_final_evaluation": False},
        "weak_supervision": "2051 document-scoped verification labels are rule mappings of human stance, not human factual verification.",
        "updated_readiness": {
            "Traditional NLP baselines": "READY WITH LIMITATIONS: existing pair exports support exploratory work, but verified factual ground truth is unavailable.",
            "Three-class claim-evidence verification": "READY WITH LIMITATIONS: labels are weak stance mappings; human factual review is pending.",
            "AraBERT/MARBERT fine-tuning": "READY WITH LIMITATIONS: weak pair labels exist; model-specific input validation and independent ground truth remain needed.",
            "Claim-only vs. claim-evidence pair experiments": "NOT READY for matched experiments: claim credibility split exports and original assignments are missing; recovered source labels do not establish matched splits.",
            "Context Analysis Layer evaluation": "NOT READY: context presentation and independently reviewed context labels are unavailable.",
        },
        "quality_analysis_status": quality["status"],
        "second_reviewer": "No second reviewer has submitted reviews." if quality["reviewer_count"] < 2 else "Multiple reviewers have submitted reviews; inspect overlap before interpreting agreement.",
        "second_reviewer_available": quality["reviewer_count"] >= 2,
        "human_review_quality_report": (
            "reports/haneen_human_review_quality_report.json"
            if quality["status"] == "SUFFICIENT_FOR_DESCRIPTIVE_REPORT" else None
        ),
    }
    atomic_write(path, json_bytes(baseline))
    if quality["status"] == "SUFFICIENT_FOR_DESCRIPTIVE_REPORT":
        quality["generated_utc"] = now()
        atomic_write(root / "reports" / "haneen_human_review_quality_report.json", json_bytes(quality))
    return baseline["phase1_extension"]


def prepare_extension(root=ROOT, target=300, seed=42):
    root = Path(root).resolve()
    pool, mappings, transitions, hashes = verified_pool(root)
    proposals = notebook_proposals(root)
    mapping_bytes = b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8") for row in mappings)
    write_once(root / "data" / "recovered" / "arastance_export_source_mapping.jsonl", mapping_bytes)
    write_once(root / "data" / "recovered" / "notebook_annotation_proposals.json", json_bytes({
        "source": "Literal proposal definitions in the existing notebook; not complete original annotation files or review history.",
        "proposal_definitions": proposals,
    }))
    proposed_manifest = make_manifest(pool, hashes, target, seed)
    manifest_path = root / MANIFEST_PATH
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest != proposed_manifest:
            raise ValueError("Existing sampling manifest differs from current inputs or settings; it was not overwritten.")
    else:
        old_manifests = [
            root / "data" / "annotations" / "haneen_review_sampling_manifest.json",
            root / "data" / "annotations" / "haneen_review_sampling_manifest_v2.json",
            root / "data" / "annotations" / "haneen_review_sampling_manifest_v3.json",
        ]
        progress_path = root / PROGRESS_PATH
        if any(path.exists() for path in old_manifests):
            prior_reviews = read_records(root / REVIEW_PATH)
            progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {"drafts": {}}
            if prior_reviews or any(progress.get("drafts", {}).values()):
                raise ValueError("A previous manifest has reviews or drafts; preserve them and migrate explicitly before creating v4.")
        write_once(manifest_path, json_bytes(proposed_manifest))
        manifest = proposed_manifest
    with review_lock(root):
        review_path = root / REVIEW_PATH
        if not review_path.exists():
            write_once(review_path, b"")
        progress_path = root / PROGRESS_PATH
        if not progress_path.exists():
            write_once(progress_path, json_bytes({"version": 1, "drafts": {}}))
        reviews = human_reviews(root, manifest)
        atomic_write(root / "reports" / "haneen_label_provenance_report.json",
                     json_bytes(build_provenance(pool, transitions, proposals, hashes)))
        summary = update_summary(root, manifest, reviews, proposals)
    return {"manifest": manifest, "summary": summary}


def save_draft(root, reviewer, record_id, answers):
    with review_lock(root):
        path = root / PROGRESS_PATH
        progress = json.loads(path.read_text(encoding="utf-8"))
        progress["drafts"].setdefault(reviewer, {})[record_id] = {"answers": answers, "updated_utc": now()}
        atomic_write(path, json_bytes(progress))


def save_review(root, manifest, reviewer, record_id, answers):
    if not valid_text(reviewer):
        raise ValueError("Reviewer identifier is required.")
    if record_id not in {r["record_id"] for r in manifest["selected_records"]}:
        raise ValueError("Record is not in the review manifest.")
    selected = {r["record_id"]: r for r in manifest["selected_records"]}
    if record_id not in selected:
        raise ValueError("Record is not in the review manifest.")
    for field, options in LABELS.items():
        if answers.get(field) not in options:
            raise ValueError(f"An explicit valid {field} is required.")
    if any(field not in answers or not isinstance(answers[field], str) for field in TEXT_FIELDS):
        raise ValueError("All text fields must be explicitly answered; use an empty string when appropriate.")
    with review_lock(root):
        reviews = human_reviews(root, manifest)
        if any(r["record_id"] == record_id and r["reviewer_id"] == reviewer for r in reviews):
            raise ValueError("This reviewer already submitted this record.")
        record = {"record_id": record_id, "reviewer_id": reviewer, "review_timestamp": now(),
                  "existing_weak_label": selected[record_id]["existing_label"],
                  "existing_source_label": selected[record_id]["source"].get(
                      "original_label", selected[record_id]["source"].get("stance")),
                  "normalized_source_label": selected[record_id]["source"].get("normalized_label"),
                  "label_provenance": selected[record_id]["label_provenance"],
                  **{field: answers[field] for field in (*LABELS, *TEXT_FIELDS)}}
        with (root / REVIEW_PATH).open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        progress_path = root / PROGRESS_PATH
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        progress.get("drafts", {}).get(reviewer, {}).pop(record_id, None)
        atomic_write(progress_path, json_bytes(progress))
        reviews.append(record)
        update_summary(root, manifest, reviews, notebook_proposals(root))
    return record


def correct_review(root, manifest, reviewer, record_id, answers):
    """Replace one submitted review while retaining the prior version in an audit log."""
    root = Path(root).resolve()
    if not valid_text(reviewer):
        raise ValueError("Reviewer identifier is required.")
    for field, options in LABELS.items():
        if answers.get(field) not in options:
            raise ValueError(f"An explicit valid {field} is required.")
    if any(field not in answers or not isinstance(answers[field], str) for field in TEXT_FIELDS):
        raise ValueError("All text fields must be explicitly answered; use an empty string when appropriate.")
    with review_lock(root):
        reviews = human_reviews(root, manifest)
        old = next((r for r in reviews if r["record_id"] == record_id and r["reviewer_id"] == reviewer), None)
        if old is None:
            raise ValueError("There is no submitted review by this reviewer to correct.")
        selected = {r["record_id"]: r for r in manifest["selected_records"]}[record_id]
        corrected = {
            "record_id": record_id, "reviewer_id": reviewer, "review_timestamp": now(),
            "corrects_review_timestamp": old["review_timestamp"],
            "existing_weak_label": selected["existing_label"],
            "existing_source_label": selected["source"].get(
                "original_label", selected["source"].get("stance")),
            "normalized_source_label": selected["source"].get("normalized_label"),
            "label_provenance": selected["label_provenance"],
            **{field: answers[field] for field in (*LABELS, *TEXT_FIELDS)},
        }
        audit_path = root / REVIEW_AUDIT_PATH
        with audit_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps({"action": "CORRECT", "prior": old, "replacement": corrected},
                                    ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        current = [r for r in reviews if not (r["record_id"] == record_id and r["reviewer_id"] == reviewer)]
        current.append(corrected)
        data = b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8") for row in current)
        atomic_write(root / REVIEW_PATH, data)
        update_summary(root, manifest, current, notebook_proposals(root))
    return corrected


def review_next(reviewer_id, root=ROOT, record_id=None):
    """Prompt for one review; :save leaves a draft, never a submitted annotation."""
    root = Path(root).resolve()
    if not valid_text(reviewer_id):
        raise ValueError("Provide a nonempty reviewer identifier.")
    manifest = json.loads((root / MANIFEST_PATH).read_text(encoding="utf-8"))
    reviews = human_reviews(root, manifest)
    completed = {r["record_id"] for r in reviews if r["reviewer_id"] == reviewer_id}
    candidates = [r for r in manifest["selected_records"] if r["record_id"] not in completed]
    if record_id is not None:
        candidates = [r for r in candidates if r["record_id"] == record_id]
    if not candidates:
        print("No matching unreviewed record is available for this reviewer.")
        return
    selected = candidates[0]
    pool, _, _, hashes = verified_pool(root)
    if hashes != manifest["input_sha256"]:
        raise ValueError("Source or export fingerprints changed; review is stopped.")
    row = next(item for item in pool if item["record_id"] == selected["record_id"])
    from IPython.display import HTML, display
    if row["dataset"] == "AraStance":
        original = source_lookup(root)[row["record_id"]]
        fields = [
            ("Dataset", row["dataset"]), ("Record ID", row["record_id"]),
            ("Project split", row["split"]), ("Original source split", row["source"]["source_split"]),
            ("Claim", row["claim"]), ("Evidence document", row["document"]),
            ("Original claim", original["claim"]), ("Original document", original["article"]),
            ("Source", f"{row['source']['source_file']}, CSV row {row['source']['source_csv_row']}; "
                       f"source stance {row['source']['stance']}. Publisher and original presentation context unavailable."),
        ]
    else:
        source = row["source"]
        fields = [
            ("Dataset", row["dataset"]), ("Record ID", row["record_id"]),
            ("Original raw claim (before encoding repair)", source["original_claim"]),
            ("Repaired claim for review", row["claim"]),
            ("Evidence document", "Not retrieved. URLs are references only and may be inaccessible."),
            ("Raw fact-check description (before encoding repair)", source["original_description"]),
            ("Repaired fact-check description (not necessarily the original presentation)",
             row["presentation_context"]),
            ("Source", f"{source['source_file']}, CSV row {source['source_csv_row']}; "
                       f"{source['fact_checker']}, {source['date']}. Project split UNKNOWN."),
            ("Original outlet label", source["original_label"]),
            ("Dataset normalized label (not a project factual label)", source["normalized_label"]),
            ("Raw source label before encoding repair", source["raw_original_label"]),
            ("Fact-check URL", source["source_url"]), ("Claim URLs", source["claim_urls"]),
            ("Evidence URLs (not fetched)", source["evidence_urls"]),
        ]
    fields.extend([
        ("Existing weak pair-verification label", row["weak_verification_label"] or "not available"),
        ("Label provenance", row["label_provenance"]),
    ])
    display(HTML("".join(f"<p><b>{html.escape(label)}</b></p><pre style='white-space:pre-wrap'>"
                         f"{html.escape(str(value))}</pre>" for label, value in fields)))
    print("No human answer is preselected.")
    progress = json.loads((root / PROGRESS_PATH).read_text(encoding="utf-8"))
    answers = dict(progress.get("drafts", {}).get(reviewer_id, {}).get(row["record_id"], {}).get("answers", {}))
    fields = [*LABELS, *TEXT_FIELDS]
    print("Enter :save at any prompt to save a draft and stop. Enter - for an explicitly empty text answer.")
    for field in fields:
        if field in answers:
            continue
        options = LABELS.get(field)
        while True:
            try:
                value = input(f"{field}" + (f" {', '.join(options)}" if options else "") + ": ").strip()
            except (EOFError, KeyboardInterrupt):
                save_draft(root, reviewer_id, row["record_id"], answers)
                print("Draft saved; resume with the same reviewer identifier.")
                return
            if value == ":save":
                save_draft(root, reviewer_id, row["record_id"], answers)
                print("Draft saved; no review submitted.")
                return
            if options:
                value = value.upper()
                if value not in options:
                    print("Choose one of the displayed options.")
                    continue
            elif value == "-":
                value = ""
            elif not value:
                print("Enter text or - to explicitly leave this field empty.")
                continue
            answers[field] = value
            save_draft(root, reviewer_id, row["record_id"], answers)
            break
    save_review(root, manifest, reviewer_id, row["record_id"], answers)
    print("Review saved. Run review_next again to continue.")


def review_quality(root=ROOT):
    root = Path(root).resolve()
    manifest = json.loads((root / MANIFEST_PATH).read_text(encoding="utf-8"))
    return quality_analysis(human_reviews(root, manifest), manifest)
