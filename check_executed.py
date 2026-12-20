"""Inspect an executed notebook and report which cells errored.

Used by Run-Overnight.ps1 after nbconvert --allow-errors, because allow-errors
makes nbconvert exit 0 even when cells raised. An error cell is a failure of the
training step: the caller treats a non-zero exit here as a failed run.

For every error cell it also prints the tail of what that cell printed before it
raised, because the useful detail often sits there (a mocked-test table, an
assertion's own numbers).

Output is made ASCII-safe before it is written: the Windows console is cp1252,
and one box-drawing or Arabic character in a cell's output must never be able to
kill the checker while it is reporting a failure.

Usage:  python check_executed.py PATH_TO_EXECUTED.ipynb
Exit code: 0 when no cell errored, 1 when at least one did, 2 on a usage error.
"""

import io
import json
import sys

TAIL_LINES = 60


def make_stdout_safe():
    """Never let a console encoding turn a report into a crash."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name)
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            try:
                setattr(sys, stream_name,
                        io.TextIOWrapper(stream.buffer, encoding="utf-8", errors="replace"))
            except Exception:
                pass


def safe(text, limit=None):
    """ASCII-only rendering of arbitrary notebook output."""
    if not isinstance(text, str):
        text = str(text)
    if limit is not None and len(text) > limit:
        text = text[:limit]
    try:
        return text.encode("ascii", "backslashreplace").decode("ascii")
    except Exception:
        return "<unprintable output>"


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
    make_stdout_safe()
    if len(argv) != 2:
        print("usage: python check_executed.py EXECUTED.ipynb", file=sys.stderr)
        return 2
    try:
        with open(argv[1], encoding="utf-8") as handle:
            notebook = json.load(handle)
    except Exception as error:
        print(safe("cannot read the executed notebook: %s: %s"
                   % (type(error).__name__, error)))
        return 1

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
              % (item["cell"], safe(item["ename"]), safe(item["evalue"]),
                 safe(item["first_line"])))
        stream = [line for line in item["stream"].splitlines() if line.strip()]
        if stream:
            print("    last output from cell %d before it raised:" % item["cell"])
            for line in stream[-TAIL_LINES:]:
                print("      " + safe(line, limit=400))

    tail = cell_source(cells[-1]) if cells else ""
    if "preds_arafacts.jsonl" in tail:
        print("last cell is the AraFacts scoring cell")
    if errored:
        print("")
        print("The cells above raised. The training step is reported as failed.")
    return 1 if errored else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
