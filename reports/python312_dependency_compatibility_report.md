# Python 3.12 dependency and regression report

## Result

The corrected requirements install into a separate Windows x86-64 Python
3.12.10 virtual environment. All 27 direct requirements are installed;
`pip check` reports no broken requirements.
The checks listed below were newly executed in that environment; historical
reports and notebook outputs were not replaced.

The environment is `.venv-py312`; its interpreter is
`.venv-py312\Scripts\python.exe`. Its private base runtime is
`.python312-runtime\cpython-3.12.10-windows-x86_64-none\python.exe`.
The original Python 3.11 environment remains separate.

## Dependency decisions

- PyAV 19.0.2 installed, but actual Faster-Whisper 1.2.1 file transcription
  failed: that version passes the `metadata_errors` argument removed in PyAV
  19. The final pin is `av==18.1.1`, the latest 18.x release; its Windows
  ABI3 wheel supports Python 3.12. Actual file transcription and notebook
  audio decoding were rerun successfully after the change.
- The previous `torch==2.15.0+cpu` pin could not resolve from the standard
  index and excluded GPU use. PyTorch 2.15.0 is retained using the official
  CUDA 13.2 Windows/Python 3.12 wheel, pinned by URL and SHA-256.
- CTranslate2 4.9.2 uses CUDA 12; the requirements pin its CUDA 12 cuBLAS,
  runtime, NVRTC and cuDNN 9 libraries. PyTorch's CUDA 13.2 wheel includes
  its own CUDA libraries. Both GPU stacks were exercised together below.
- Project direct dependencies remain version-pinned; unnecessary explicit
  pins of transitive packages were removed. Notebook/Jupyter support and
  PyArrow for the project's Parquet data are included.

## Windows GPU setup

The notebook's existing ASR configuration remains CPU/int8. No model or
device configuration was changed. For an explicitly GPU-enabled run, set the
DLL search path **before** starting Python or Jupyter from the project root:

```powershell
$nvidia = '.\.venv-py312\Lib\site-packages\nvidia'
$cudaBins = @(
    (Join-Path $nvidia 'cublas\bin')
    (Join-Path $nvidia 'cuda_nvrtc\bin')
    (Join-Path $nvidia 'cuda_runtime\bin')
    (Join-Path $nvidia 'cudnn\bin')
)
$env:PATH = ($cudaBins -join ';') + ';' + $env:PATH
& .\.venv-py312\Scripts\jupyter.exe notebook
```

These settings affect only that PowerShell session and its child processes.
On the tested machine, setting the NVIDIA wheel `bin` directories in
`PATH` made both stacks work reliably in either import order. A GPU run
without custom CUDA `PATH` entries also passed once CTranslate2 initialized,
so those entries are not universally required; whether to set them depends on
the machine's Windows DLL search path. In a separate fresh-process probe with
no added NVIDIA paths, the first CTranslate2 GPU initialization failed because
`cublas64_12.dll` was not found. Use the setup above if that happens. The
tested driver was NVIDIA 610.74 on
an RTX 5050 Laptop GPU, compute capability 12.0. Other machines require an
appropriate NVIDIA driver.

## Newly executed checks

| Check | Result and scope |
|---|---|
| Requirements | Final `uv pip install -r requirements.txt` checked all 27 direct requirements; all 27 are installed, and `python -m pip check` found no broken requirements. |
| Imports | All 22 audited notebook/project dependency imports succeeded in Python 3.12.10. |
| NLP dependencies | NumPy, pandas, PyArrow, datasets, SciPy and scikit-learn interoperated on a small in-memory dataset and classifier. |
| Jupyter | `nbformat` validated the 131-cell notebook, Jupyter's contents manager loaded it, and an actual temporary Python 3.12 kernel executed code. |
| PyAV | The existing notebook decoder processed a valid WAV; empty, corrupt, silent and unsupported audio were rejected in isolated tests. |
| CPU ASR | The actual notebook Input Agent decoded and transcribed synthetic English speech using the pinned tiny Faster-Whisper model on CPU/int8. |
| GPU ASR and PyTorch | A real tiny Whisper transcription ran on CUDA/float16, and PyTorch CUDA tensor and convolution operations succeeded before and after it. Both PyTorch-first and CTranslate2-first process orders passed. |
| CUDA/cuDNN | CUDA 12 cuDNN 9.29.0 loaded and reported CUDA runtime 12.9; PyTorch reported CUDA 13.2 and cuDNN 9.26. The mixed stacks passed the bounded GPU checks above. |
| Input Agent | All 21 existing synthetic integration checks and the nine original input-validation cases passed, covering routing, preprocessing, confidence, retry limits, confirmation, JSON handoff and traces. |
| Human Review | Existing 25 unittest cases passed. Notebook-native review functions also passed synthetic checks for blind display, draft resumption, duplicate prevention, corrections and missing evidence. No real review was submitted. |
| Context Analysis | All four existing output classes were exercised using controlled NLI responses. The actual existing tokenizer, notebook NLI function and model-loading API also ran with a tiny randomly initialized DeBERTa model. |
| Dataset and leakage | Read-only validation with `save=False` matched the historical dataset, relationship, preprocessing, export and leakage results. Available export integrity and exact/normalized cross-split leakage checks passed. |

The GPU test consumed Faster-Whisper's segment generator, so it actually ran
inference. Synthetic English speech is a runtime smoke test, **not** a
validation of Arabic transcription accuracy. The context model test uses random
weights and does not validate the pretrained model's predictions.

The original tests can be rerun from the project root with:

```powershell
& .\.venv-py312\Scripts\python.exe -m pip check
& .\.venv-py312\Scripts\python.exe -m unittest discover -s tests -p 'test_haneen_phase1*.py' -q
```

Other probes executed the actual notebook functions from temporary test
harnesses and used temporary data; they did not execute the full notebook,
which contains cells that write project exports and reports.

## Remaining limitations

- The original real-audio recovery, robustness and confirmation suites could
  not run: `data\processed\standardized_candidates.jsonl`, the FLEURS audio
  manifest and samples 05, 06 and 10 are absent. Synthetic recovery and
  confirmation checks and actual CPU/GPU Whisper smoke inference passed.
- All three `claim_credibility` split exports remain missing, so the existing
  split-completeness check remains FAIL. Source/publisher leakage, semantic
  near-duplicate leakage, independent pair truth and context ground truth
  remain unverified. These are pre-existing data limitations, not new
  dependency test failures.
- The full pretrained context model and Arabic ASR accuracy were not tested.
  The existing Transformers `torch_dtype` argument works but emits a
  deprecation warning. The GPU checks cover the tested hardware and small
  workloads, not every model or hardware configuration.

## Preservation and changed paths

- Modified: `requirements.txt`.
- Added: `reports\python312_dependency_compatibility_report.md`.
- Added environment trees: `.venv-py312\` and `.python312-runtime\`.
- SHA-256 comparison found all 48 other captured project files unchanged.
  The notebook hash remains
  `85f0666e8b4994c29487f0af2ef1b3add4501126cf26ff93b106545251f777e2`.
  The sample manifest remains
  `97227d3f9c706b9198c17b4ab9712901e2ef9a8e28b8661b580e9a9968f88103`;
  the human-review JSONL remains empty with SHA-256
  `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`.
- The Python 3.11 package inventory is unchanged. No model training,
  notebook rewrite, split regeneration, source-data modification, commit or
  push was performed.

## Upstream references

- [Faster-Whisper PyAV 19 incompatibility](https://github.com/SYSTRAN/faster-whisper/issues/1738)
- [Faster-Whisper 1.2.1 GPU requirements](https://github.com/SYSTRAN/faster-whisper/blob/v1.2.1/README.md#gpu)
- [CTranslate2 release notes, including CUDA 12 Blackwell support](https://github.com/OpenNMT/CTranslate2/blob/v4.9.2/CHANGELOG.md)
