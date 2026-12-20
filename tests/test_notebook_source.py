import tempfile
import unittest
from pathlib import Path

from notebook_source import read_notebook_sources, replace_notebook_sources


class NotebookSourceTests(unittest.TestCase):
    def test_source_replacement_preserves_saved_output_bytes(self):
        notebook = (
            b'{"cells":[{"cell_type":"code","id":"synthetic-cell",'
            b'"source":["print(1)\\n"],"outputs":[{"output_type":"stream",'
            b'"text":["SYNTHETIC_OUTPUT_SENTINEL\\n"]}],"execution_count":1}],'
            b'"metadata":{},"nbformat":4,"nbformat_minor":5}'
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "synthetic.ipynb"
            path.write_bytes(notebook)
            source_cell = read_notebook_sources(path)[0]
            output_marker = b'"outputs":'
            original_output_bytes = notebook[notebook.index(output_marker):]

            self.assertEqual(source_cell.source, "print(1)\n")
            replace_notebook_sources(path, {"synthetic-cell": "print(2)\n"})

            updated = path.read_bytes()
            self.assertIn(b'"outputs":', updated)
            self.assertEqual(
                updated[updated.index(output_marker):],
                original_output_bytes,
            )
            self.assertEqual(
                read_notebook_sources(path)[0].source,
                "print(2)\n",
            )


if __name__ == "__main__":
    unittest.main()
