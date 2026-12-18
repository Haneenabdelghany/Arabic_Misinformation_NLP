# Input and Data Agent

The main project entry point is [README.md](README.md). This page is a concise
agent-specific guide; [ASR configuration](ASR_CONFIGURATION.md) is authoritative
for the current runtime and reproducibility limits.

## Input and Data Agent

The agent processes written and spoken Arabic claims and prepares them for verification.

## Main Features

- Arabic text preprocessing and validation.
- Arabic speech recognition.
- Automatic GPU and CPU selection.
- Automatic CPU fallback after GPU failures.
- Autonomous transcription recovery.
- Automatic abstention when a transcript stays unreliable (no human confirmation).
- Structured JSON handoff.
- Structured handoff to a separate verification workflow; the Input Agent does
  not itself issue a factual or context verdict.

## Final ASR Results

These are saved historical results, not a fresh evaluation from this checkout.
The original optimization manifest and pinned Parquet are currently unavailable;
see [ASR configuration and reproducibility notes](ASR_CONFIGURATION.md).

| Metric | Before | After |
|---|---|---|
| Model | Whisper Small | Whisper Large-v3 |
| WER | 29.40% | 13.41% |
| CER | 9.37% | 4.16% |
| Processing speed | 6.01x | 10.37x real-time |

- Relative WER reduction: 54.39%.
- Held-out recordings: 40.
- ASR configurations evaluated: 10.
- Research targets achieved: 4/4.
- Agent integration tests passed: 26/26.
- Fresh-process CPU portability: PASSED.

## Final Configuration

- Primary model: Whisper Large-v3 GPU FP16.
- CPU fallback: Whisper Small INT8.
- Tested GPU: NVIDIA GeForce RTX 5050 Laptop GPU.
- Maximum logical transcription attempts: 2 total (the initial call plus one
  recovery attempt); GPU-to-CPU fallback can add backend work within an attempt.

## Installation

Use Python 3.12 and the recorded dependencies in requirements.txt.

The four NVIDIA packages in `requirements-gpu-windows.txt` are also included in
`requirements.txt`; the GPU file alone is not a complete environment.

## Usage

Main notebook: [current annotated notebook](Arabic_Misinformation_Agentic_Pipeline.ipynb)

See [notebook structure](NOTEBOOK_STRUCTURE.md) and
[ASR configuration](ASR_CONFIGURATION.md) for workflow order, explicit
initialization, and reproducibility limitations. The former
`RUN_ASR_RESEARCH` experiment workflow is not in the current notebook.

Public agent functions:

- run_input_agent_autonomous(user_input) — runtime path used by the Orchestrator and Supervisor

Legacy helpers kept for earlier ASR experiments (not called by the runtime):
`run_input_agent_v3(user_input)`, `confirm_audio_claim(agent_message, confirmed_text)`.

Written claims do not need a model. Explicit speech processing requires a
locally cached CPU checkpoint; call `initialize_speech(use_gpu=True)` to
request GPU setup. Checkpoints are not downloaded by these loaders.

## Limitations

- Severe background noise affects transcription accuracy.
- Spoken claims whose transcript stays below the reliability checks are not analyzed (automatic abstention).
- No additional model training was performed.
- Full reproduction on another computer remains unverified.
- Live multi-agent integration remains pending.
- Independent context analysis evaluation remains pending.
