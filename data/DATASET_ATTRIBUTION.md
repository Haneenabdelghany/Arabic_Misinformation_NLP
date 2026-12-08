# Dataset Attribution

Dataset: AraStance (2021)

Authors: Tariq Alhindi, Amal Alabdulkarim,
Ali Alshehri, Muhammad Abdul-Mageed, Preslav Nakov.

Source: https://huggingface.co/datasets/strombergnlp/ara-stance

Paper: https://arxiv.org/abs/2104.13559

License: CC BY 4.0
https://creativecommons.org/licenses/by/4.0/

Modifications:
- Data cleaning and deduplication
- Arabic text preprocessing
- Label mapping
- Leakage-aware dataset splitting
- Class weight calculation

Verification labels are weak stance-based labels.

Dataset: AraFacts (2021)

Authors: Zien Sheikh Ali, Watheq Mansour, Tamer Elsayed,
and Abdulaziz Al-Ali.

Source: https://huggingface.co/datasets/arbml/AraFacts

Paper: https://aclanthology.org/2021.wanlp-1.26/

License: CC BY-NC 4.0 (attribution required; noncommercial use only).
The original dataset repository is https://gitlab.com/bigirqu/AraFacts.
The mirror's files are pinned and checksummed in
`data/recovered/RECOVERY_PROVENANCE.md`; do not infer project split
assignments from its single raw parquet file.

Modifications:
- Reconstructed the notebook-recorded CSV from the pinned parquet
- Repaired recoverable encoding corruption using the notebook's function
- Preserved source and normalized fact-check labels separately
