# Dataset recovery provenance

## AraStance source files

- Dataset: AraStance, Alhindi, Alabdulkarim, Alshehri, Abdul-Mageed and Nakov (2021).
- Source: https://huggingface.co/datasets/strombergnlp/ara-stance
- Paper: https://arxiv.org/abs/2104.13559
- License: Creative Commons Attribution 4.0 International, https://creativecommons.org/licenses/by/4.0/
- Pinned repository revision: `08c220ebcca353ac76fb681fa2224aa8ce2641ef`.
- Files are downloaded without authentication into `data/recovered/arastance_2022/`, separately from the original project paths. They are source data, not the project's leakage-aware splits.
- The source's LFS SHA-256 values below are verified after download. The saved notebook output shows the same hash prefixes and row counts; its abbreviated hashes alone do not prove complete identity.

| File | Expected SHA-256 | Source rows |
|---|---|---:|
| `arastance_train.csv` | `6517c57b701d0df9d2800b8d275ac5fcedac323798c1632322062649670c582b` | 2848 |
| `arastance_valid.csv` | `e4cd1b2c7ee96e3ed87810949e28d63186321075a5e7c0eff3254ab171865f67` | 569 |
| `arastance_test.csv` | `1f22ba28e9bb302ba8d4a61af764ee126a6c60fa77896f87bb5e590c9f11f240` | 646 |

Pinned download pattern: `https://huggingface.co/datasets/strombergnlp/ara-stance/resolve/08c220ebcca353ac76fb681fa2224aa8ce2641ef/<filename>`. Dataset card and LFS metadata were inspected at that revision. Source stance annotations are crowdsourced according to the dataset card; the detailed annotation process is not specified there.

## AraFacts

The notebook names `arbml/AraFacts` at https://huggingface.co/datasets/arbml/AraFacts. Its Hugging Face card does not state a license, but the original dataset repository states CC BY-NC 4.0 at https://gitlab.com/bigirqu/AraFacts/-/raw/master/LICENSE and the ARBML catalog explicitly links this mirror and records the same license at https://raw.githubusercontent.com/ARBML/masader/main/datasets/arafacts.json. **Noncommercial use only**, with attribution. Authors: Zien Sheikh Ali, Watheq Mansour, Tamer Elsayed, and Abdulaziz Al-Ali; paper: https://aclanthology.org/2021.wanlp-1.26/.

The recovery source is the 6,222-row parquet file from pinned repository revision `a33b6be24c79b6df9b472ee1bbc57bf9a40b4917`: `https://huggingface.co/datasets/arbml/AraFacts/resolve/a33b6be24c79b6df9b472ee1bbc57bf9a40b4917/data/train-00000-of-00001-09119bcab074e0b9.parquet`. The source LFS SHA-256 `01e06be3ca6d28124102c00f36006f00a1870e728a00dd414b5a9189cecded61` was verified. The pinned parquet and both reproducibly derived CSVs are stored separately under `data/recovered/arafacts_2022/`.

| Artifact | Rows | SHA-256 | Status |
|---|---:|---|---|
| Pinned source parquet | 6,222 | `01e06be3ca6d28124102c00f36006f00a1870e728a00dd414b5a9189cecded61` | Recovered and verified |
| Reconstructed `arafacts_original.csv` | 6,222 | `5623e8e4cdbbb187823c0ed73c3d1ee723369df70e332f8b04e58adcea2b783f` | Exact match to notebook-recorded hash |
| `arafacts_encoding_repaired.csv` | 6,222 | `f078140e0038671675e31815c6720dee5036b93dd31e729522167dc3fd019a24` | Reconstructed with the notebook's repair function; 25,947 recoverable field values corrected, two unresolved values preserved; exact match to notebook-recorded hash |

The original CSV is a byte-for-byte reconstruction from the pinned parquet, not the lost original local file. The repaired CSV is a reproducible derived artifact, not proof the entire original standardized dataset or its claim-credibility splits were recovered. The newer original dataset repository has a different number of rows and must not be substituted silently.

Original claim-credibility split assignments, processed data, review histories, and annotations cannot be inferred from aggregate metadata or recreated by downloading raw AraStance. Missing files and any partial recovery must remain explicitly distinguished.
