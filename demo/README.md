# Live online-search demo and policy-free pipeline notebook

Added to branch `Final_inshallah`. This page records what was added, what the saved outputs actually show (including the failures), and what was **not** verified.

## Contents

| Path | What it is |
|---|---|
| `Arabic_Misinformation_Agentic_Pipeline_overnight.ipynb` (repo root) | The branch's Master notebook plus the new section **LIVE ONLINE SEARCH DEMONSTRATION** (11 cells appended at the end, cells 231-241) and a presentation-only observer hook in two existing cells (`agentic-supervisor`, `agentic-report`). The other 229 cells are unchanged. |
| `main_pipline.ipynb` (repo root) | Stand-alone pipeline notebook with the policy/authorization layer and the `RUN_PIPELINE` gate removed. 38 cells (26 code cells, all executed); only `run-pipeline` produces output, and it is saved. |
| `demo/arabic-pipeline-end-to-end.webm` | 53.8 s screen recording (1280x850) of the demo section in JupyterLab. |
| `demo/arabic-pipeline-end-to-end.js` | The Playwright script that produced the recording. |
| `demo/recorded_demo_verification.json` | Facts read back from the recorded runs (queries, page statuses, model scores, errors). |

## What the demo section does

Arabic claim (typed text, uploaded audio, audio-file path or microphone) -> internal retrieval -> Supervisor coverage/routing decision -> live `ddgs:text` search using the Supervisor's query strategies -> page fetch + trafilatura extraction -> passage ranking -> Haneen stance + NLI -> existing Verdict Layer.

Every step is rendered from the runtime data of that run (tables, expandable JSON, clickable source links). All inputs go through `run_live_online_demo(...)`, which calls the existing `run_agentic_verification(...)`; no search, ranking, model, threshold, budget, retry or verdict logic was re-implemented. Speech uses Whisper **large-v3 on CUDA FP16** (recorded: `device: cuda`, `compute_type: float16`, `hardware_fallback_used: false`).

Configured providers are DDGS text/news and Arabic Wikipedia. In every saved run the Supervisor invoked only `ddgs:text`; `ddgs:news` and `wikipedia:ar` are shown as "NOT INVOKED BY SUPERVISOR", so the saved outputs do **not** demonstrate the Wikipedia provider.

### Changes to existing cells (additive)

- `agentic-supervisor`: optional `observer=None`; a no-op `_notify_runtime_observer` helper (presentation errors are printed to stderr and swallowed); notifications from `_record` and `_call` (tool start / result / error). Exceptions are still re-raised exactly as before.
- `agentic-report`: `run_agentic_verification(..., observer=None)` passes the observer through to the Supervisor.

### Demo cells

| Index | Cell id | Purpose |
|---|---|---|
| 231 | `live-online-demo-introduction` | Overview, prerequisite cell ids, input modes |
| 232 | `live-online-demo-presentation` | Presentation helpers, internal retriever from the Train corpus, the three sample claims, `run_live_online_demo` |
| 233 | `live-online-demo-inputs` | Interactive panel: text, upload, audio path, microphone |
| 235 | `live-online-demo-primary-run` | Primary external-search scenario (runs automatically) |
| 237 | `live-online-demo-speech-check` | Microphone-configuration check (nothing recorded) and speech recognition of a public FLEURS Arabic sample |
| 239 | `spoken-end-to-end-run` | The FLEURS recording through the full pipeline |
| 241 | `internal-end-to-end-run` | Dataset claim (first Train row) through the same pipeline |

(234, 236, 238, 240 are markdown headings.) Sample claims, used as inputs only: internal `ظهور علم مصر على برج خليفة`; external `منظمة الصحة العالمية توافق على لقاح جديد ضد الملاريا للأطفال`; uncertain `ستتوقف شبكة الإنترنت في جميع أنحاء العالم لمدة أسبوع في الشهر المقبل` (selectable in the panel, **not** run in the saved outputs).

## Saved results

| Run | DDGS attempts (status) | Results | Pages attempted / extracted | Ranked | Model-analysed evidence | Verdict | Stop reason |
|---|---|---|---|---|---|---|---|
| Primary (text, WHO malaria vaccine claim) | 3 (NO_RESULTS, NO_RESULTS, OK) | 7 | 6 / 6 | 6 | 0 | `INSUFFICIENT_EVIDENCE` | `PAGE_BUDGET_EXHAUSTED` |
| Spoken (FLEURS recording, large-v3) | 3 (NO_RESULTS, NO_RESULTS, OK) | 7 | 6 / 5 | 6 | 0 | `INSUFFICIENT_EVIDENCE` | `PAGE_BUDGET_EXHAUSTED` |
| Internal (first Train claim) | 3 (NO_RESULTS x3) | 0 | 0 / 0 | 0 | 1 (internal) | `INSUFFICIENT_EVIDENCE` | `QUERY_STRATEGIES_EXHAUSTED` |

- **Primary:** the Supervisor judged the online evidence inadequate (`TOO_FEW_DISTINCT_SITES_WITH_MATCHING_PASSAGES`: one qualifying site, two required) and abstained. Stance/NLI were not run because no evidence qualified.
- **Spoken:** the transcribed claim was `تشكلت في المحيط الأطلسي اليوم عشر عاصفة مسمى لموسم الأعاصير الأطلسية العاصفة شبه الاستوائية جيري`. `www.aljazeera.net` failed with `ConnectionError ... getaddrinfo failed` (DNS) and is kept in the output. Two of the five extracted pages are YouTube pages whose extracted text is only footer boilerplate. No stance/NLI predictions were produced.
- **Internal:** stance `Unrelated` (Agree 0.0185, Disagree 0.0407, Discuss 0.0400, Unrelated 0.9008; checkpoint `results/haneen_arastance_full_data_20261222T013914192232Z/standard_cross_entropy/best_checkpoint`) and NLI `contradiction` (entailment 0.00086, neutral 0.00917, contradiction 0.98997; `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`). The run also records `RuntimeError: LOOP_GUARD: repeated action blocked (internal_evidence_analysis)` in `analysis_errors`.
- `recorded_demo_verification.json` therefore says `"clean_end_to_end_success": false`.

`main_pipline.ipynb` (`run-pipeline`, saved): `Outcome: EVIDENCE_ANALYZED | route: INTERNAL_THEN_ONLINE | online invoked: True | factual verdict: SUPPORTED` for the same WHO claim; its decision trace also contains an online step that returned `NO_RESULTS`. A verdict is an uncalibrated model signal, not a guarantee of truth.

## Limitations and things not verified

1. **Not a clean end-to-end pass.** Both external runs ended in abstention, the internal run records the `LOOP_GUARD` error, and one page failed to resolve.
2. **`LOOP_GUARD` is existing behaviour.** It is raised by the Supervisor's repeated-action guard (`AutonomousSupervisor._call`). The branch's original cells, without any observer code, produce the same error and verdict on the same internal claim (checked on a throwaway kernel), so the hooks did not introduce it. It was not changed or suppressed.
3. **Live results vary.** The same WHO claim returned `INSUFFICIENT_EVIDENCE` in the saved demo output but `SUPPORTED` in `main_pipline.ipynb` and in an unsaved re-execution of the demo cells (1 DDGS attempt, 7 results, 4 of 6 pages extracted, 4 model-analysed items).
4. **Where the saved outputs come from.** They and the recording were produced on the author's local copy of the Master (243 cells, older base), not by executing this exact file. This file was checked separately by running its 26 prerequisite cells plus the 6 demo code cells on a throwaway copy: 32 of 32 cells ran without a cell-level exception. Those outputs were not saved here, and the rest of the notebook was not re-executed.
5. **Widgets.** Four `application/vnd.jupyter.widget-view+json` outputs have no saved widget state; some viewers will show "model not found" for them. The HTML/text outputs are intact.
6. **Paths and counters.** Saved outputs contain local `D:\term 7\NLP\Final project\...` paths (no user names). Execution counts of the demo cells (27-34) come from a different kernel session than the older cells and are not sequential.
7. **Recording script.** It was recorded against the local copy, where the spoken and internal cells sit at indices 240 and 242; in this notebook they are 239 and 241. The script checks the cell ids and throws otherwise, so change those indices to replay it. Only the local output folder was replaced by a placeholder.
8. **Scope.** The policy removal applies to `main_pipline.ipynb`. The Master still contains its original cell `notebook-migration-safety-policy`, and the repo still contains `safety_policy.py`, `safety/` and related files; they were left untouched.

## Re-running

- Python 3.12 environment from `requirements.txt`. The inputs cell also imports `sounddevice` (tested with 0.5.3), which `requirements.txt` does not list.
- The datasets (`data/`) and trained checkpoints (`results/`) are **not** in this repository; they must be present in the project root, so the notebooks cannot be re-run from a bare clone.
- Run the 26 prerequisite cells listed in `live-online-demo-introduction`, in notebook order, with the project root as working directory, then cells 232-241.
- Needs internet access (DDGS, page retrieval). The speech cells are configured for a CUDA GPU (`initialize_speech(use_gpu=True)`, large-v3 FP16), and the speech-check cell also queries the default microphone input.
