# Shaza ASR Configuration — Current Notebook Path

## Source of truth

Shaza's current Speech Pipeline is embedded in cell `mig-speech-pipeline` (index 46) of each of the three active notebooks. It is the notebook's `SpeechPipeline` class and associated loaders/decoder; it is not the separate `haneen_speech_pipeline.py` implementation. The active notebooks do not import or delegate to that standalone module.

Phase F added the centralized policy check to Shaza's actual notebook execution path. The guarded functions and adapters are documented in `results\phase_f_targeted_asr_remediation\ASR_EXECUTION_PATH_AUDIT.md`. Authorization is checked through `safety_policy.require_authorized_context` for the ASR operation; no separate speech authorization mechanism was introduced.

## Preserved design

The existing notebook implementation retains its CPU Whisper `small`/`int8` path, optional GPU `large-v3`/`float16` path, local-only model loading, Arabic transcription, PyAV audio decoding/resampling, and existing reliability/recovery behavior. This guide records source configuration only; it does not assert that weights, audio, CUDA, or runtime dependencies are available.

The primary Shaza adapters are cells `a1bf5209`, `5f20ac14`, and `b4fccad7` (indices 64, 68, and 78). The two agentic notebooks additionally define `run_input_agent_autonomous` in cell `agentic-shaza-autonomous` (index 83). The reorganized notebook does not include that same autonomous adapter.

## Authorization and limits

The real `safety\authorization_registry.json` remains empty. No model initialization, audio preprocessing, transcription, inference, or authorization grant is permitted by this staging. Do not invoke ASR cells or use notebook flags as a substitute for central authorization.

Phase F's 14 mocked tests are historical synthetic evidence. They did not execute real Whisper/audio and do not certify protection against arbitrary same-process Python execution. Dense embedding weights are a separate finding and remain **DEFERRED — NOT FIXED, OUT OF SCOPE**.

## External artifacts

Audio under `audio\`, local Whisper model cache, and all model weights are intentionally absent. The requirements list is pinned for Python 3.12 on Windows, but this phase installed nothing and validated no hardware/runtime behavior. Saved notebook outputs and audio files were not inspected.
