"""Pinned local source provenance and write-once AraFacts recovery utilities."""


import csv


import os


from pathlib import Path


from haneen_phase1_validation import sha256


ROOT = Path(__file__).resolve().parent


REVISION = "08c220ebcca353ac76fb681fa2224aa8ce2641ef"


SOURCE_FILES = {
    "train": ("arastance_train.csv", 2848, "6517c57b701d0df9d2800b8d275ac5fcedac323798c1632322062649670c582b"),
    "validation": ("arastance_valid.csv", 569, "e4cd1b2c7ee96e3ed87810949e28d63186321075a5e7c0eff3254ab171865f67"),
    "test": ("arastance_test.csv", 646, "1f22ba28e9bb302ba8d4a61af764ee126a6c60fa77896f87bb5e590c9f11f240"),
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
