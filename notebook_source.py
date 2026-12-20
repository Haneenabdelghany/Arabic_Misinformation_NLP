"""Read or replace notebook source cells without decoding saved outputs."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Mapping


@dataclass(frozen=True)
class NotebookSource:
    index: int
    cell_id: str | None
    cell_type: str | None
    source: str
    start: int
    end: int


class _NotebookReader:
    def __init__(self, path: Path) -> None:
        self.stream: BinaryIO = path.open("rb")
        self._peeked: bytes | None = None
        self.offset = 0

    def close(self) -> None:
        self.stream.close()

    def peek(self) -> bytes:
        if self._peeked is None:
            self._peeked = self.stream.read(1)
        return self._peeked

    def get(self) -> bytes:
        value = self.peek()
        self._peeked = None
        if value:
            self.offset += 1
        return value

    def whitespace(self) -> None:
        while self.peek() in (b" ", b"\t", b"\r", b"\n"):
            self.get()

    def string(self, *, decode: bool) -> tuple[str | None, int, int]:
        start = self.offset
        if self.get() != b'"':
            raise ValueError("Invalid notebook JSON string")
        raw = bytearray(b'"') if decode else None
        escaped = False
        while True:
            char = self.get()
            if not char:
                raise ValueError("Unterminated notebook JSON string")
            if raw is not None:
                raw.extend(char)
            if escaped:
                escaped = False
            elif char == b"\\":
                escaped = True
            elif char == b'"':
                break
        end = self.offset
        value = json.loads(raw.decode("utf-8")) if raw is not None else None
        return value, start, end

    def skip_value(self) -> None:
        self.whitespace()
        char = self.peek()
        if char == b'"':
            self.string(decode=False)
            return
        if char == b"{":
            self.get()
            self.whitespace()
            if self.peek() == b"}":
                self.get()
                return
            while True:
                self.whitespace()
                self.string(decode=False)
                self.whitespace()
                if self.get() != b":":
                    raise ValueError("Invalid notebook JSON object")
                self.skip_value()
                self.whitespace()
                separator = self.get()
                if separator == b"}":
                    return
                if separator != b",":
                    raise ValueError("Invalid notebook JSON object separator")
        elif char == b"[":
            self.get()
            self.whitespace()
            if self.peek() == b"]":
                self.get()
                return
            while True:
                self.skip_value()
                self.whitespace()
                separator = self.get()
                if separator == b"]":
                    return
                if separator != b",":
                    raise ValueError("Invalid notebook JSON array separator")
        else:
            while self.peek() and self.peek() not in b",]} \t\r\n":
                self.get()

    def source_value(self) -> tuple[str, int, int]:
        self.whitespace()
        start = self.offset
        if self.peek() == b'"':
            value, _, end = self.string(decode=True)
            return str(value), start, end
        if self.peek() != b"[":
            self.skip_value()
            return "", start, self.offset
        self.get()
        parts = []
        self.whitespace()
        if self.peek() == b"]":
            self.get()
            return "", start, self.offset
        while True:
            self.whitespace()
            value, _, _ = self.string(decode=True)
            parts.append(str(value))
            self.whitespace()
            separator = self.get()
            if separator == b"]":
                return "".join(parts), start, self.offset
            if separator != b",":
                raise ValueError("Notebook cell source must be a string array")

    def cell(self, index: int) -> NotebookSource:
        if self.get() != b"{":
            raise ValueError("Invalid notebook cell")
        cell_id = None
        cell_type = None
        source = ""
        source_start = -1
        source_end = -1
        self.whitespace()
        while self.peek() != b"}":
            key, _, _ = self.string(decode=True)
            self.whitespace()
            if self.get() != b":":
                raise ValueError("Invalid notebook cell property")
            if key == "source":
                source, source_start, source_end = self.source_value()
            elif key in ("id", "cell_type"):
                self.whitespace()
                value, _, _ = self.string(decode=True)
                if key == "id":
                    cell_id = value
                else:
                    cell_type = value
            else:
                self.skip_value()
            self.whitespace()
            separator = self.get()
            if separator == b"}":
                break
            if separator != b",":
                raise ValueError("Invalid notebook cell separator")
            self.whitespace()
        if source_start < 0:
            raise ValueError(f"Notebook cell {cell_id or index} has no source field")
        return NotebookSource(index, cell_id, cell_type, source, source_start, source_end)

    def cells(self) -> list[NotebookSource]:
        self.whitespace()
        if self.get() != b"[":
            raise ValueError("Notebook cells must be an array")
        self.whitespace()
        result = []
        if self.peek() == b"]":
            self.get()
            return result
        while True:
            self.whitespace()
            result.append(self.cell(len(result)))
            self.whitespace()
            separator = self.get()
            if separator == b"]":
                return result
            if separator != b",":
                raise ValueError("Invalid notebook cells separator")

    def read(self) -> list[NotebookSource]:
        self.whitespace()
        if self.get() != b"{":
            raise ValueError("Notebook root must be a JSON object")
        self.whitespace()
        while self.peek() != b"}":
            key, _, _ = self.string(decode=True)
            self.whitespace()
            if self.get() != b":":
                raise ValueError("Invalid notebook root property")
            if key == "cells":
                return self.cells()
            self.skip_value()
            self.whitespace()
            separator = self.get()
            if separator == b"}":
                break
            if separator != b",":
                raise ValueError("Invalid notebook root separator")
            self.whitespace()
        raise ValueError("Notebook has no cells array")


def read_notebook_sources(path: Path) -> list[NotebookSource]:
    reader = _NotebookReader(Path(path))
    try:
        return reader.read()
    finally:
        reader.close()


def replace_notebook_sources(path: Path, replacements: Mapping[str, str]) -> None:
    """Replace selected cell source fields; every other notebook byte is copied unchanged."""
    path = Path(path)
    cells = read_notebook_sources(path)
    by_id = {cell.cell_id: cell for cell in cells if cell.cell_id is not None}
    if len(by_id) != sum(cell.cell_id is not None for cell in cells):
        raise ValueError(f"Notebook contains duplicate cell IDs: {path.name}")
    missing = set(replacements) - by_id.keys()
    if missing:
        raise ValueError(f"Notebook source cells not found: {sorted(missing)}")
    edits = []
    for cell_id, source in replacements.items():
        cell = by_id[cell_id]
        if cell.cell_type != "code":
            raise ValueError(f"Refusing to edit a non-code cell: {cell_id}")
        source_lines = source.splitlines(keepends=True)
        encoded = json.dumps(source_lines, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        edits.append((cell.start, cell.end, encoded))
    edits.sort()

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.source-patch-", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as target, path.open("rb") as source_stream:
            position = 0
            for start, end, replacement in edits:
                source_stream.seek(position)
                remaining = start - position
                while remaining:
                    chunk = source_stream.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise ValueError("Notebook changed while source replacements were being applied")
                    target.write(chunk)
                    remaining -= len(chunk)
                target.write(replacement)
                position = end
            source_stream.seek(position)
            while True:
                chunk = source_stream.read(1024 * 1024)
                if not chunk:
                    break
                target.write(chunk)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary_name, path)
    except Exception:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
        raise

