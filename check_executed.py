"""Inspect an executed notebook and report which cells errored.

Used by Run-Overnight.ps1 after nbconvert --allow-errors, because allow-errors
makes nbconvert exit 0 even when cells raised. An error cell is a failure of the
training step: the caller treats a non-zero exit here as a failed run, not as
something to continue past.

For every error cell it also prints the tail of what that cell printed before it
raised, because the useful detail often sits there (the mocked-test cell prints
its pass/fail table before it raises).

Usage:  python check_executed.py PATH_TO_EXECUTED.ipynb
Exit code: 0 when no cell errored, 1 when at least one did, 2 on a usage error.
"""

import json
import sys

TAIL_LINES = 40


def cell_source(cell):
    return "".join(cell.get("source", []))


def cell_stream_text(cell):
    parts = []
    for output in cell.get("outputs", []):
        if output.get("output_type") == "stream":
            parts.append("".join(output.get("text") or []))
        elif output.get("output_type") == "execute_result":
            data = output.get("data") or {}
            if "text/plain" in data:
                parts.append("".join(data["text/plain"] or []))
    return "".join(parts)


def main(argv):
    if len(argv) != 2:
        print("usage: python check_executed.py EXECUTED.ipynb", file=sys.stderr)
        return 2
    with open(argv[1], encoding="utf-8") as handle:
        notebook = json.load(handle)

    cells = notebook.get("cells", [])
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    errored = []
    for index, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        for output in cell.get("outputs", []):
            if output.get("output_type") == "error":
                first = cell_source(cell).strip().splitlines()
                errored.append(
                    {
                        "cell": index,
                        "ename": output.get("ename"),
                        "evalue": (output.get("evalue") or "")[:400],
                        "first_line": first[0][:120] if first else "",
                        "stream": cell_stream_text(cell),
                    }
                )
                break

    print("code cells: %d" % len(code_cells))
    print("error cells: %d" % len(errored))
    for item in errored:
        print("  cell %d: %s: %s  <- %s"
              % (item["cell"], item["ename"], item["evalue"], item["first_line"]))
        stream = [line for line in item["stream"].splitlines() if line.strip()]
        if stream:
            print("    last output from cell %d before it raised:" % item["cell"])
            for line in stream[-TAIL_LINES:]:
                print("      " + line[:400])

    tail = cell_source(cells[-1]) if cells else ""
    if "preds_arafacts.jsonl" in tail:
        print("last cell is the AraFacts scoring cell")
    return 1 if errored else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
