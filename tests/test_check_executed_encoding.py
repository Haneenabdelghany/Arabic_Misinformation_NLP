import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "check_executed.py"


class CheckExecutedEncodingTests(unittest.TestCase):
    def test_cp1252_console_preserves_error_report_with_unicode_output(self):
        notebook = {
            "cells": [{
                "cell_type": "code",
                "source": ["print('\u258f')"],
                "outputs": [
                    {"output_type": "stream", "text": ["progress \u258f"]},
                    {"output_type": "error", "ename": "Error\u258f",
                     "evalue": "\u0639", "traceback": []},
                ],
            }]
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "executed.ipynb"
            path.write_text(json.dumps(notebook), encoding="utf-8")
            env = dict(os.environ, PYTHONIOENCODING="cp1252:strict")
            result = subprocess.run(
                [sys.executable, str(SCRIPT), str(path)],
                capture_output=True, env=env, check=False,
            )
        self.assertEqual(result.returncode, 1, result.stderr)
        output = result.stdout.decode("cp1252")
        self.assertIn("error cells: 1", output)
        self.assertIn("Error\\u258f", output)
        self.assertIn("\\u0639", output)
        self.assertIn("progress \\u258f", output)
        self.assertEqual(result.stderr, b"")


if __name__ == "__main__":
    unittest.main()
