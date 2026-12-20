"""Pinned local source provenance and write-once AraFacts recovery utilities."""


import os


from pathlib import Path


from safety_policy import SafetyViolation, deny_test_access, load_primary_rows


ROOT = Path(__file__).resolve().parent


REVISION = "08c220ebcca353ac76fb681fa2224aa8ce2641ef"


SOURCE_FILES = {
    "train": ("arastance_train.csv", 2848, "6517c57b701d0df9d2800b8d275ac5fcedac323798c1632322062649670c582b"),
    "validation": ("arastance_valid.csv", 569, "e4cd1b2c7ee96e3ed87810949e28d63186321075a5e7c0eff3254ab171865f67"),
}


RELEVANCE = {"Agree": "RELEVANT", "Disagree": "RELEVANT", "Discuss": "RELEVANT", "Unrelated": "UNRELATED"}


SOURCE_DIR = Path("data") / "recovered" / "arastance_2022"


ARAFACTS_DIR = Path("data") / "recovered" / "arafacts_2022"


ARAFACTS_SOURCE_SHA256 = "01e06be3ca6d28124102c00f36006f00a1870e728a00dd414b5a9189cecded61"


ARAFACTS_RAW_SHA256 = "5623e8e4cdbbb187823c0ed73c3d1ee723369df70e332f8b04e58adcea2b783f"


ARAFACTS_REPAIRED_SHA256 = "f078140e0038671675e31815c6720dee5036b93dd31e729522167dc3fd019a24"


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


def source_lookup(root, *, include_test=False):
    if include_test:
        deny_test_access("legacy source lookup")
    root = Path(root).resolve()
    if root != ROOT.resolve():
        raise SafetyViolation("Source lookup is restricted to the configured project root")

    lookup = {}
    for policy_split, source_split in (("train", "train"), ("development", "validation")):
        rows = load_primary_rows(policy_split)
        name, source_count, _ = SOURCE_FILES[source_split]
        source_offset = 0 if source_split == "train" else SOURCE_FILES["train"][1]
        for row in rows:
            if (row.get("policy_split") != policy_split
                    or row.get("source_split") != source_split
                    or row.get("membership_decision") != (
                        "train_included" if policy_split == "train"
                        else "development_evaluation_included"
                    )):
                raise SafetyViolation("Central source lookup returned an unapproved membership row")
            if not all(
                isinstance(row.get(field), str)
                for field in ("id", "claim", "article", "stance", "group_id")
            ):
                raise SafetyViolation("Central source lookup returned an incomplete source record")
            try:
                csv_row = int(row["csv_row"])
            except (KeyError, TypeError, ValueError) as exc:
                raise SafetyViolation("Central source lookup returned an invalid source row") from exc
            source_row_index = csv_row - 2
            if not 0 <= source_row_index < source_count:
                raise SafetyViolation("Central source lookup returned an out-of-range source row")
            uid = f"ARASTANCE_{source_split}_{row['id']}_{source_offset + source_row_index}"
            if uid in lookup:
                raise SafetyViolation(f"Duplicate approved source identifier: {uid}")
            lookup[uid] = {
                **row,
                "source_split": source_split,
                "source_row_index": source_offset + source_row_index,
                "source_file": (SOURCE_DIR / name).as_posix(),
                "source_csv_row": csv_row,
            }
    return lookup
