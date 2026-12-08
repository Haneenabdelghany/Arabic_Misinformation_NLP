"""Reproduce the notebook's AraFacts CSV exports from the pinned source parquet."""

import ast
import hashlib
import io
import json
from pathlib import Path
import re
import unicodedata

from haneen_phase1_extension import ROOT, sha256, write_once


SOURCE_SHA256 = "01e06be3ca6d28124102c00f36006f00a1870e728a00dd414b5a9189cecded61"
RAW_SHA256 = "5623e8e4cdbbb187823c0ed73c3d1ee723369df70e332f8b04e58adcea2b783f"
REPAIRED_SHA256 = "f078140e0038671675e31815c6720dee5036b93dd31e729522167dc3fd019a24"


def recover_arafacts(root=ROOT):
    import pandas as pd

    root = Path(root).resolve()
    directory = root / "data" / "recovered" / "arafacts_2022"
    source = directory / "train-00000-of-00001-09119bcab074e0b9.parquet"
    if sha256(source) != SOURCE_SHA256:
        raise ValueError(f"Unexpected AraFacts parquet fingerprint: {source}")
    notebook = json.loads((root / "Data_and_Speech_Pipeline.ipynb").read_text(encoding="utf-8"))
    nodes = []
    for cell in notebook["cells"]:
        text = "".join(cell.get("source", []))
        if cell.get("cell_type") != "code" or "def diagnose_encoding" not in text:
            continue
        for node in ast.parse(text).body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "encoding_markers" for target in node.targets
            ):
                nodes.append(node)
            elif isinstance(node, ast.FunctionDef) and node.name in {"contains_arabic_letters", "diagnose_encoding"}:
                nodes.append(node)
    if len(nodes) != 3:
        raise ValueError("The original notebook encoding-repair definitions were not found uniquely.")
    namespace = {"re": re, "unicodedata": unicodedata}
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), "notebook", "exec"), namespace)
    source_frame = pd.read_parquet(source)
    if source_frame.shape != (6222, 13):
        raise ValueError(f"Unexpected AraFacts dimensions: {source_frame.shape}")
    raw = source_frame.to_csv(index=False).encode("utf-8-sig")
    if hashlib.sha256(raw).hexdigest() != RAW_SHA256:
        raise ValueError("Reconstructed raw CSV differs from the original notebook checksum.")
    frame = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig", dtype=str, keep_default_na=False)
    corrections = 0
    for column in frame.columns:
        values = []
        for value in frame[column]:
            recovered, status = namespace["diagnose_encoding"](value)
            if status == "RECOVERABLE":
                value = recovered
                corrections += 1
            values.append(value)
        frame[column] = values
    repaired = frame.to_csv(index=False).encode("utf-8-sig")
    if corrections != 25947 or hashlib.sha256(repaired).hexdigest() != REPAIRED_SHA256:
        raise ValueError("Reconstructed repaired CSV differs from the original notebook checksum.")
    write_once(directory / "arafacts_original.csv", raw)
    write_once(directory / "arafacts_encoding_repaired.csv", repaired)
    return {"rows": len(frame), "corrections": corrections, "raw_sha256": RAW_SHA256,
            "repaired_sha256": REPAIRED_SHA256}


if __name__ == "__main__":
    print(json.dumps(recover_arafacts(), indent=2))
