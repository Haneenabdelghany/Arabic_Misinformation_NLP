# ASR Configuration

## Source of truth

In the [current annotated notebook](Arabic_Misinformation_Agentic_Pipeline.ipynb),
the static settings are in cell `020bb03e` and the speech implementation is in
cell `mig-speech-pipeline`. Shaza's historical implementation reference is
commit [`edaf122f49c6fe7d93773748ce1771b01f363b0f`](https://github.com/Haneenabdelghany/Arabic_Misinformation_NLP/commit/edaf122f49c6fe7d93773748ce1771b01f363b0f),
authored by `shaza29`. Phase 1 extracted the runtime to the speech module.

The settings cell does not load models. Text processing needs no model.
For explicitly authorized speech processing, `initialize_speech()` loads the
local CPU checkpoint; `initialize_speech(use_gpu=True)` also probes GPU
availability. Both CPU and GPU checkpoint loaders use `local_files_only=True`.
The current notebook does not contain the old ASR research/optimization or
manifest-bound evaluation cells; those are historical, not execution steps.

## CPU baseline and FLEURS

| Setting | Value |
|---|---|
| Baseline model | Whisper `small` |
| Device / compute type | `cpu` / `int8` |
| Language / task | Arabic (`ar`) / transcription |
| Sample rate | 16,000 Hz |
| Supported formats | `.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`, `.webm` |
| Baseline decoding | Beam 5, temperature 0.0, `condition_on_previous_text=False` |
| FLEURS dataset | `google/fleurs`, configuration `ar_eg`, split `test` |
| Pinned revision | `6989e5bd2dc37546a93ae5d857bc04325e6a3738` |
| Baseline sample count | First 20 valid records in dataset order |
| Shared audio path | `audio/`; baseline collection under `audio/fleurs_ar_eg/` |
| Baseline manifest / result | `audio/fleurs_ar_eg/audio_manifest.json`; `results/asr_evaluation_results.json` |

`decode_arabic_audio` uses PyAV, rejects missing, empty, unsupported, or
non-audio files, resamples to mono 16 kHz floating-point samples, and returns
a finite contiguous `float32` waveform. The earlier notebook's FLEURS
cache-miss acquisition cell and its conflicting `Audio` imports are not part
of the current notebook.

## GPU deployment and CPU fallback

| Setting | Selected value |
|---|---|
| Primary model | Whisper `large-v3` |
| Device / compute type | `cuda` / `float16` |
| Language | Arabic (`ar`) |
| Initial beam | 5 |
| Temperature | 0.0 |
| VAD | Disabled on the initial attempt |
| Previous-text conditioning | Disabled |
| CPU fallback | Whisper `small`, `cpu`, `int8` |

The Windows GPU setup checks for a CUDA device, discovers NVIDIA runtime DLLs
in the active Python environment, registers DLL directories, and checks for
CUDA 12 runtime/cuBLAS and cuDNN 9 libraries. CTranslate2 capability probing
requires `int8_float16`; this is only an availability signal, not proof that
the selected `float16` model can load or run. The deployment model is loaded
lazily from the local cache when a valid audio input needs it. A GPU load or
inference exception records its exception type and routes the operation to
the existing CPU transcription function. CPU failures are not represented as
successful GPU fallback.

## Historical research and evaluation settings

The following describe saved historical experiments, not workflows in the
current notebook. No training, model comparison, or held-out rerun is provided.

| Setting | Value |
|---|---|
| Development / held-out recordings | 30 / 40 |
| Total optimization collection | 70 |
| Sampling seed | 42 |
| Pinned local Parquet | `data/raw/fleurs_ar_eg_test_6989e5b.parquet` |
| Optimization audio / manifest | `audio/fleurs_ar_eg_optimization/`; `optimization_manifest.json` |
| Model comparison output | `results/asr_model_development_comparison.json` |
| Tuning output | `results/asr_advanced_optimization.json` |
| Adaptive evaluation output | `results/asr_adaptive_development_evaluation.json` |
| Frozen final config / held-out results | `results/asr_final_configuration.json`; `results/asr_final_heldout_evaluation.json` |

The model-comparison configurations are source-backed development experiments:

| Name | Model | Compute | Beam | VAD |
|---|---|---|---:|---|
| Small_GPU_INT8_FP16 | small | int8_float16 | 5 | off |
| Small_GPU_FP16 | small | float16 | 5 | off |
| Small_GPU_Optimized | small | int8_float16 | 10 | on |
| Medium_GPU_INT8_FP16 | medium | int8_float16 | 5 | off |
| Turbo_GPU_INT8_FP16 | turbo | int8_float16 | 5 | off |
| LargeV3_GPU_INT8_FP16 | large-v3 | int8_float16 | 5 | off |

The historical tuning stage compared Large-v3 and Turbo using beam 5 or 10,
with `float16` or `int8_float16`. Noise
conditions are clean, 0 dB, and -5 dB. Adaptive routing compares Turbo and
Large-v3 using the recorded `(log-probability, no-speech)` thresholds
`(-1.0, 0.6)`, `(-0.7, 0.4)`, and `(-0.5, 0.3)`. These are experiment
settings, not additional deployment models.

The saved final held-out evaluation compared Small CPU INT8 on clean audio, Small GPU
INT8-FP16 on clean audio, and Turbo/Large-v3 GPU FP16 across clean, 0 dB, and
-5 dB conditions. The saved results state that the held-out set was not used
for model selection. The current notebook reads the saved summary; it does not
validate the missing optimization manifest or rerun that evaluation.

## Input Agent validation, recovery, and abstention

| Setting | Value |
|---|---:|
| Minimum log probability | -1.0 |
| Maximum no-speech probability | 0.6 |
| Minimum / maximum duration | 0.25 / 120 seconds |
| Minimum RMS | 0.0001 |
| Maximum input size | 25 MB |
| Initial / recovery beam | 5 / 10 |
| `maximum_attempts` | 2 total logical attempts, including the initial attempt |
| Recovery VAD | Off initially; on for recovery calls |
| Recovery audio directory | `audio/fleurs_ar_eg/` |
| Recovery samples | `sample_05.wav`, `sample_06.wav`, `sample_10.wav` |
| Recovery conditions | Clean, 0 dB, -5 dB |

The implementation loops from attempt number 1 through `maximum_attempts`
inclusive; the value `2` allows one initial call and at most one recovery
attempt. A GPU-to-CPU fallback
can also result in more than one backend call within a logical attempt.
The runtime uses `run_input_agent_autonomous`: a transcript that passes the
reliability checks is handed off directly; one that still fails them after
recovery returns `ABSTAINED_UNRELIABLE_INPUT`. No person is asked to confirm or
correct it. `run_input_agent_v3` and `confirm_audio_claim` (the earlier
confirmation-enabled interface) remain only as legacy helpers and are not called
by the runtime. The agent produces no factual verification label and does not
itself dispatch a downstream agent.

The notebook's deployment mapping and module defaults record the selected
model/device/precision; the removed historical `FINAL_ASR_SETTINGS` is not a
current notebook setting.

## Historical artifacts and reproducibility boundary

The checked-in historical final configuration and held-out evaluation both
record manifest digest
`3735b31cdd299b009195cd993d916825753189831c1059410cf0e3f47ba79908`.
They report 40 held-out recordings, 320 measured transcriptions, and clean
Large-v3 WER/CER of 13.41% / 4.16%. These are saved historical results, not a
new run or a fresh verification of the manifest.

The optimization manifest and pinned Parquet are absent from this checkout.
The baseline manifest under `audio/fleurs_ar_eg/` describes a different
collection and must not substitute for the missing optimization manifest.
Without the original manifest and matching recordings, the held-out
evaluation cannot be reproduced or its recorded digest reverified. Restore
those original artifacts through their documented provenance before
attempting research evaluation; any regenerated collection must be treated
as a new evaluation artifact.
