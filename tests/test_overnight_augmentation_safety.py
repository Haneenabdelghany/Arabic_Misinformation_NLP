import unittest
from pathlib import Path

from notebook_source import read_notebook_sources
from safety_policy import SafetyViolation


NOTEBOOK = Path(__file__).resolve().parents[1] / "Arabic_Misinformation_Agentic_Pipeline_overnight.ipynb"


class OvernightAugmentationSafetyTests(unittest.TestCase):
    def test_historical_augmentation_is_denied_before_any_cell_work(self):
        source = next(
            cell.source for cell in read_notebook_sources(NOTEBOOK)
            if cell.cell_type == "code" and cell.cell_id == "overnight-augmentation"
        )
        self.assertTrue(source.startswith(
            "from safety_policy import deny_unverified_augmentation\n"
            "deny_unverified_augmentation("
        ))
        with self.assertRaisesRegex(SafetyViolation, "Unverified augmentation is denied"):
            exec(compile(source, str(NOTEBOOK), "exec"), {})


if __name__ == "__main__":
    unittest.main()
