# Arabic Misinformation Detection and Evidence Retrieval

## Input and Data Agent

The agent processes written and spoken Arabic claims and prepares them for verification.

## Main Features

- Arabic text preprocessing and validation.
- Arabic speech recognition.
- Automatic GPU and CPU selection.
- Automatic CPU fallback after GPU failures.
- Autonomous transcription recovery.
- Mandatory audio confirmation.
- Structured JSON handoff.
- Context analysis.

## Final ASR Results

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
- Maximum logical transcription attempts: 2.

## Installation

Use Python 3.12 and the recorded dependencies in requirements.txt.

Optional NVIDIA GPU dependencies are provided in requirements-gpu-windows.txt.

## Usage

Main notebook: Data_and_Speech_Pipeline_Reorganized.ipynb

Keep RUN_ASR_RESEARCH = False for standard deployment.

Public agent functions:

- run_input_agent_v3(user_input)
- confirm_audio_claim(agent_message, confirmed_text)

Required datasets, test recordings and pretrained models must be available locally.

## Limitations

- Severe background noise affects transcription accuracy.
- User confirmation is mandatory for spoken claims.
- No additional model training was performed.
- Full reproduction on another computer remains unverified.
- Live multi-agent integration remains pending.
- Independent context analysis evaluation remains pending.
