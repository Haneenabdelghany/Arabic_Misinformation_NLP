# Current Notebook Structure

This guide describes source cells in the two staged notebooks. It does not authorize or recommend executing them. Saved outputs were not inspected in Phase G.1.

| Notebook | Cells | Description |
|---|---:|---|
| `Arabic_Misinformation_Agentic_Pipeline_overnight.ipynb` | 204 | The single complete project notebook. Includes the in-notebook Shaza pipeline, approved evidence retrieval, Haneen handoff, autonomous Supervisor/report path, training/checkpoint subsystem, and the overnight augmentation, calibration, embedding, arm-comparison and AraFacts cells. |
| `Data_and_Speech_Pipeline_Reorganized_110_cells.ipynb` | 151 | Legacy filename, kept as a test fixture because the suite loads it by filename. Contains core Shaza/Haneen/Jana and resumable orchestrator cells, but not the full agentic Supervisor/report path. |

`Arabic_Misinformation_Agentic_Pipeline.ipynb` (193 cells) was removed from this consolidated copy: its 193 cells all appear, in the same order, inside the overnight notebook, so the index references to it below are historical.

## Key source cells

Both staged notebooks share `mig-project-helpers` (index 11), `mig-speech-pipeline` (46), and the main Shaza adapter cells (`a1bf5209`, `5f20ac14`, and `b4fccad7` at indices 64, 68, and 78). In the overnight notebook, `agentic-shaza-autonomous` is at index 83.

Haneen's `haneen-stance-handoff` is at index 98 in the overnight notebook and index 91 in the reorganized notebook. The internal `runtime-orchestrator` is at index 101 in the overnight notebook and index 94 in the reorganized notebook. The evidence corpus source cell is index 111 in the overnight notebook and index 104 in the reorganized notebook. The overnight notebook inserts 11 cells after index 148, so its later indices shift; address cells by ID, not by index.

Only the overnight notebook contains `AutonomousSupervisor` (`agentic-supervisor`, index 146) and `run_agentic_verification` (`agentic-report`, index 148). The reorganized notebook's `run_notebook_verification` path is not a substitute for that agentic flow.

## Runtime controls

The notebooks contain training and optional runtime cells whose configuration flags may be enabled. Those flags are not a security boundary. The central authorization policy must allow a matching operation, and the real staged registry remains empty; protected model operations are unavailable. Do not use Run All. For ASR security details, see `ASR_CONFIGURATION.md` and the Phase F audit in `results\phase_f_targeted_asr_remediation\`.

No notebook or cell was executed to create this guide. Cell numbers/IDs and source references were obtained from a source-only parser.
