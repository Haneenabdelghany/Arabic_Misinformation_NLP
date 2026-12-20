# RTX 5050 execution report

## Outcome

**PASS WITH LIMITATIONS:** real CUDA tensor computation and Faster-Whisper/
CTranslate2 inference ran on the RTX 5050. This was an infrastructure smoke
test using an already cached **tiny** checkpoint and synthetic English audio,
not the notebook's configured Whisper **small** checkpoint. The configured
Whisper Small and pretrained context-model weights are not present in the
checked local Hugging Face cache. Consequently, full project end-to-end
execution and actual pretrained context inference are **BLOCKED**; no
replacement model was presented as the configured project model.

## Hardware and environment

- GPU 0: NVIDIA GeForce RTX 5050 Laptop GPU, UUID
  `GPU-e9cd0843-4bd7-97ff-25c4-e631f397d273`, PCI `00000000:01:00.0`.
- Driver 610.74; driver-reported CUDA UMD 13.3; compute capability 12.0;
  20 multiprocessors; 8,151 MiB reported VRAM.
- `.venv-py312`: Python 3.12.10, PyTorch 2.15.0+cu132 compiled for
  CUDA 13.2, `torch.cuda.is_available() == True`, cuDNN available, version
  92600. CTranslate2 4.9.2, Faster-Whisper 1.2.1, PyAV 18.1.1,
  Transformers 5.26.0, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1,
  ipykernel 7.4.0, notebook 7.6.6. `pip check` passed.
- Before testing, `nvidia-smi` reported 0 MiB used, 7,910 MiB free and
  0% utilization. After the measured process exited it again reported
  0 MiB used, 7,910 MiB free and 0% utilization.

## Measured CUDA workloads

**PASS:** a float32 64-by-64 PyTorch matrix multiplication produced the
expected result on `cuda:0` after synchronization.

**PASS WITH LIMITATIONS:** Faster-Whisper loaded the locally cached
`Systran/faster-whisper-tiny` revision
`d90ca5fe260221311c53c58e660288d3deb8d356`, explicitly requested
`device="cuda"` and `compute_type="float16"`, and reported the CTranslate2
model device as `cuda`. Its segment generator was consumed on a 3.084-second
synthetic English WAV. The CUDA operation was synchronized before measuring.
Three consecutive inference latencies were 0.3534, 0.0821 and 0.0780 seconds;
a separate cold run took 17.684 seconds. These are smoke-test observations,
not benchmark or Arabic-accuracy results.

PyTorch-first and CTranslate2-first import orders both executed the GPU
transcription and a CUDA tensor operation successfully. In the sampled run,
whole-device memory use peaked at **459 MiB** and sampled GPU utilization
peaked at **0%**: the short workload was not captured as active by the coarse
`nvidia-smi` samples. The 459 MiB is a sampled, whole-device value and
included concurrent test activity, not a measured per-model peak. PyTorch
reported a 32.03 MiB peak allocation; its allocator does not include
CTranslate2 allocations. GPU execution is established by the explicit CUDA
device and completed operations, not by the zero utilization samples.

The notebook's existing ASR and context configurations use CPU; they were not
silently changed. The GPU smoke explicitly selected CUDA. For Windows CUDA DLL
setup, see `python312_dependency_compatibility_report.md`.

## Component execution map

| Component | Status | Evidence / restriction |
|---|---|---|
| PyTorch CUDA, cuDNN and CTranslate2 | PASS | Real synchronized CUDA operation; CTranslate2 GPU transcription; both import orders. |
| Transformers | PASS WITH LIMITATIONS | Imported successfully; configured pretrained mDeBERTa weights absent, so its loading and inference were not executed. |
| NumPy, pandas, scikit-learn, PyArrow, datasets, SciPy, Arabic dependencies | PASS | Imports and in-memory NumPy/pandas/scikit-learn operations completed. |
| Jupyter/IPython | PASS | Notebook schema validated with 131 cells; a temporary Python 3.12 Jupyter kernel executed code without saving notebook output. |
| Input and Data Agent | PASS WITH LIMITATIONS | 21 existing synthetic integration checks and nine original input validation cases passed; text routing, normalization, handoff and trace checked. |
| Speech input | PASS WITH LIMITATIONS | Existing PyAV decoder handled WAV; empty, corrupt, silent and unsupported audio were checked; confidence, retries and confirmation were exercised with controlled inputs. Actual notebook-agent ASR also ran on CPU using tiny and synthetic English audio. Original configured small model and Arabic fixtures were unavailable. |
| Context Analysis | BLOCKED | Four output classes were exercised using controlled NLI responses, not actual inference. The configured pretrained weights are missing; these checks do not validate the actual model. |
| Evidence retrieval | BLOCKED | The existing notebook has a pilot-record inspection helper and batch preparation, not a standalone retrieval agent. The helper rejected an unknown ID correctly. A successful real inspection requires missing `standardized_candidates.jsonl` and `verification_annotation_pilot.jsonl`; batch preparation also writes an output, so it was not run. Source-reference and successful-result behavior remain unverified. |
| Human Review | PASS WITH LIMITATIONS | 25 existing unittests and isolated notebook review-function checks passed using temporary synthetic records; no real annotation submitted or changed. |
| Existing dataset validation | PASS WITH LIMITATIONS | Read-only `save=False` checks matched the historical baseline. The three claim-credibility split exports remain absent; semantic/source leakage and independent ground truth remain unverified. |
| Final preparation, relabeling, final splits, training and final evaluation | BLOCKED | Pending Human Review and explicit safety restrictions. No such work was started. |

Original real-audio recovery, robustness and confirmation suites could not run:
`audio\fleurs_ar_eg\audio_manifest.json`, samples 05, 06 and 10, and
`data\processed\standardized_candidates.jsonl` are missing. Synthetic
audio and controlled responses cannot establish Arabic transcription quality.
No model was downloaded.

## Notebook execution record

Cell numbers are one-based; the source notebook and its saved outputs were
never executed or saved as a whole.

- **Executed full code cells:** 120 (agent definitions), 121 (test
  definitions, then its nine input-validation tests), 124 and 127 (test
  definitions only), and 131 (21 synthetic integration checks).
- **Executed extracted functions or assignments only:** 17 (missing-value
  helper), 77 (preprocessing), 89 (PyAV decoder), 104 (context normalization),
  107 (sentence-level context logic with controlled NLI responses), 113
  (review helpers), 116 (review functions against temporary synthetic files),
  and 45 (invalid-ID error path only).
- **Skipped whole code cells:** 5, 9, 13, 21, 25, 29, 33, 37, 41, 49, 53,
  57, 61, 65, 69, 73, 81, 85, 93, 97, 101 and 110. These include acquisition,
  export or report writes, data preparation, annotation/split creation,
  evaluation, or initialization requiring missing configured checkpoints and
  data. No full code cell in the preceding extracted-only list was executed.
- All remaining cells are Markdown and were not executed. Definitions of the
  original real-audio suites in 121, 124 and 127 were loaded but those suites
  were not run because their required fixtures are absent.

## Failure diagnosis

The first test-only CUDA probe used an integer matrix and failed. It was
reproduced with the full traceback:

```text
Traceback (most recent call last):
  File "<stdin>", line 3, in <module>
NotImplementedError: "addmm_cuda" not implemented for 'Long'
```

The root cause was the probe's default integer dtype, not a project failure
or unavailable GPU. Repeating the operation with float32 on CUDA passed; no
project code was changed. No other executed test failed.

## Preservation

Before and after testing, SHA-256 hashes of all 49 captured project files,
including the notebook, data, review files, existing reports and package,
matched. No real review was submitted; no datasets, splits, annotations,
model results or existing notebook outputs were modified. The only new
project file is `reports\rtx5050_full_execution_report.md`; temporary probes
and synthetic audio stayed in session storage. The existing Python 3.11
environment was not modified. No commit or push was made.
