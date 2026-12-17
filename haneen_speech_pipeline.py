"""Arabic ASR and Input Agent runtime, extracted from the research notebook."""

from __future__ import annotations

import copy
import gc
import math
import re
import time
import unicodedata
from pathlib import Path
from types import MethodType
from typing import TYPE_CHECKING, TypedDict
from uuid import uuid4

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    import numpy as np
    from numpy.typing import NDArray


SUPPORTED_AUDIO_FORMATS = frozenset({".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"})


class InputAgentConfig(TypedDict):
    minimum_log_probability: float
    maximum_no_speech_probability: float
    minimum_audio_duration: float
    maximum_audio_duration: float
    minimum_audio_rms: float
    maximum_audio_size_mb: int
    maximum_attempts: int
    initial_beam_size: int
    recovery_beam_size: int


INPUT_AGENT_CONFIG: InputAgentConfig = {
    "minimum_log_probability": -1.0,
    "maximum_no_speech_probability": 0.6,
    "minimum_audio_duration": 0.25,
    "maximum_audio_duration": 120.0,
    "minimum_audio_rms": 0.0001,
    "maximum_audio_size_mb": 25,
    "maximum_attempts": 2,
    "initial_beam_size": 5,
    "recovery_beam_size": 10,
}

# Keep DLL handles alive after an explicit configuration call.
_gpu_dll_handles = []
_gpu_loaded_libraries = {}
_DEFAULT_CALLBACK = object()


def load_local_cpu_model(model_size: str, *, device: str, compute_type: str):
    """Load a cached checkpoint only when explicitly requested."""
    from faster_whisper import WhisperModel

    return WhisperModel(model_size, device=device, compute_type=compute_type, local_files_only=True)


def configure_asr_gpu(*, dll_handles=None, loaded_libraries=None) -> bool:
    import ctypes
    import os
    import sys

    import ctranslate2

    if ctranslate2.get_cuda_device_count() == 0:
        return False

    if os.name == "nt":
        if dll_handles is None:
            dll_handles = _gpu_dll_handles
        if loaded_libraries is None:
            loaded_libraries = _gpu_loaded_libraries
        nvidia_root = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
        dll_files = list(nvidia_root.rglob("*.dll"))
        dll_directories = sorted({str(path.parent) for path in dll_files})
        for directory in dll_directories:
            dll_handles.append(os.add_dll_directory(directory))
        if dll_directories:
            os.environ["PATH"] = os.pathsep.join(dll_directories) + os.pathsep + os.environ["PATH"]
        for library in (
            "cudart64_12.dll",
            "cublasLt64_12.dll",
            "cublas64_12.dll",
            "cudnn64_9.dll",
            "cudnn_ops64_9.dll",
        ):
            matches = [path for path in dll_files if path.name.lower() == library.lower()]
            loaded_libraries[library] = ctypes.WinDLL(str(matches[0].resolve()) if matches else library)
            print(library, ": PASSED")

    return "int8_float16" in ctranslate2.get_supported_compute_types("cuda")


def recognize_input_type(
    user_input: object,
    *,
    audio_formats: Collection[str] = SUPPORTED_AUDIO_FORMATS,
    legacy_path_handling: bool = False,
) -> str:
    if isinstance(user_input, Path):
        return "AUDIO" if legacy_path_handling or user_input.suffix.lower() in audio_formats else "UNSUPPORTED_FILE"
    if not isinstance(user_input, str):
        return "INVALID"
    value = user_input.strip()
    if not value:
        return "INVALID"
    if Path(value).suffix.lower() in audio_formats:
        return "AUDIO"
    path_like = (
        bool(re.match(r"^[A-Za-z]:[\\/]", value))
        or value.startswith(("./", "../", ".\\", "..\\"))
        or bool(re.fullmatch(r"[^\s]+\.[A-Za-z0-9]{1,8}", value))
    )
    return "UNSUPPORTED_FILE" if path_like else "TEXT"


def validate_arabic_claim(text: object) -> tuple[bool, str]:
    if not isinstance(text, str):
        return False, "Input must contain text."
    text = text.strip()
    if not text:
        return False, "Input is empty."
    arabic_letters = [
        character
        for character in text
        if unicodedata.category(character).startswith("L") and "ARABIC" in unicodedata.name(character, "")
    ]
    if not arabic_letters:
        return False, "Arabic text was not detected."
    if len(re.findall(r"\w+", text)) < 2:
        return False, "Input may be incomplete."
    return True, "Input validation passed."


def edit_distance(reference: Sequence, prediction: Sequence) -> int:
    previous = list(range(len(prediction) + 1))
    for i, reference_item in enumerate(reference, start=1):
        current = [i]
        for j, predicted_item in enumerate(prediction, start=1):
                current.append(min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + int(reference_item != predicted_item),
                ))
        previous = current
    return previous[-1]


class SpeechPipeline:
    """Runtime bound to a preprocessor and an optional caller-provided local CPU model."""

    def __init__(
        self,
        preprocess: Callable[[object], str | None],
        *,
        get_cpu_model: Callable | None = None,
        sample_rate: int = 16000,
        language: str = "ar",
        audio_formats: Collection[str] = SUPPORTED_AUDIO_FORMATS,
        input_config: InputAgentConfig | None = None,
        primary_model: str = "large-v3",
        gpu_available: bool = False,
        recognize: Callable[[object], str] | None = None,
    ) -> None:
        self.preprocess = preprocess
        self._get_cpu_model = get_cpu_model
        self.sample_rate = sample_rate
        self.language = language
        self.audio_formats = audio_formats
        self.input_config = INPUT_AGENT_CONFIG.copy() if input_config is None else input_config
        self.primary_model = primary_model
        self.gpu_available = gpu_available
        self._recognize = recognize
        self.deployment_gpu_model = None

    def _require_cpu_model(self):
        if self._get_cpu_model is None:
            raise RuntimeError("Supply a local CPU ASR model before transcription.")
        return self._get_cpu_model()

    def decode_arabic_audio(self, audio_path: str | Path) -> NDArray[np.float32]:
        audio_path = Path(audio_path)
        if not audio_path.is_file():
            raise FileNotFoundError("The supplied audio file does not exist.")
        if audio_path.suffix.lower() not in self.audio_formats:
            raise ValueError("Unsupported audio file format.")
        if audio_path.stat().st_size == 0:
            raise ValueError("The supplied audio file is empty.")

        import av
        import numpy as np

        resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono", rate=self.sample_rate)
        audio_chunks = []
        with av.open(str(audio_path), mode="r") as container:
            if not container.streams.audio:
                raise ValueError("No audio stream was found.")
            for frame in container.decode(audio=0):
                for converted_frame in resampler.resample(frame):
                    audio_chunks.append(converted_frame.to_ndarray().reshape(-1))
            for converted_frame in resampler.resample(None):
                audio_chunks.append(converted_frame.to_ndarray().reshape(-1))
        if not audio_chunks:
            raise ValueError("No audio samples could be decoded.")
        waveform = np.ascontiguousarray(np.concatenate(audio_chunks), dtype=np.float32)
        assert waveform.ndim == 1
        assert waveform.size > 0
        assert np.isfinite(waveform).all()
        return waveform

    def transcribe_arabic_audio(self, audio_path: str | Path) -> dict:
        audio_path = Path(audio_path)
        start_time = time.perf_counter()
        waveform = self.decode_arabic_audio(audio_path)
        segments, information = self._require_cpu_model().transcribe(
            waveform,
            language=self.language,
            task="transcribe",
            beam_size=5,
            condition_on_previous_text=False,
            temperature=0.0,
        )
        segments = list(segments)
        raw_transcription = " ".join(segment.text.strip() for segment in segments).strip()
        normalized_claim = self.preprocess(raw_transcription)
        processing_time = time.perf_counter() - start_time
        audio_duration = float(len(waveform) / self.sample_rate)
        real_time_factor = processing_time / audio_duration if audio_duration > 0 else None
        return {
            "audio_file": audio_path.name,
            "language": information.language,
            "raw_transcription": raw_transcription,
            "normalized_claim": normalized_claim,
            "audio_duration_seconds": round(audio_duration, 3),
            "processing_time_seconds": round(processing_time, 3),
            "real_time_factor": round(real_time_factor, 3) if real_time_factor is not None else None,
            "segments": len(segments),
            "sampling_rate": self.sample_rate,
            "audio_channels": 1,
            "audio_decoding_method": "PyAV direct decoding",
            "transcription_successful": bool(normalized_claim),
        }

    def normalize_asr_evaluation(self, text: object) -> str:
        text = (self.preprocess(text) or "").casefold()
        text = "".join(character for character in text if not unicodedata.category(character).startswith("P"))
        return re.sub(r"\s+", " ", text).strip()

    def recovery_normalize_words(self, text: object) -> list[str]:
        text = (self.preprocess(text) or "").casefold()
        text = "".join(" " if unicodedata.category(character).startswith("P") else character for character in text)
        return text.split()

    def calculate_recovery_wer(self, reference: object, prediction: object) -> float | None:
        reference_words = self.recovery_normalize_words(reference)
        predicted_words = self.recovery_normalize_words(prediction)
        if not reference_words:
            return None
        errors = edit_distance(reference_words, predicted_words)
        return round(100.0 * errors / len(reference_words), 2)

    def agent_transcribe_attempt(self, waveform, beam_size: int, vad_filter: bool) -> dict:
        segments, information = self._require_cpu_model().transcribe(
            waveform,
            language=self.language,
            task="transcribe",
            beam_size=beam_size,
            condition_on_previous_text=False,
            temperature=0.0,
            vad_filter=vad_filter,
        )
        return self._describe_transcription(list(segments), information, beam_size, vad_filter)

    def transcribe_with_deployment_gpu(self, model, waveform, beam_size: int, vad_filter: bool) -> dict:
        segments, information = model.transcribe(
            waveform,
            language=self.language,
            task="transcribe",
            beam_size=beam_size,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=vad_filter,
        )
        return self._describe_transcription(segments, information, beam_size, vad_filter)

    @staticmethod
    def _describe_transcription(segments, information, beam_size: int, vad_filter: bool) -> dict:
        speech_segments = [segment for segment in segments if segment.text.strip()]
        return {
            "raw_transcription": " ".join(segment.text.strip() for segment in speech_segments).strip(),
            "language": information.language,
            "segment_count": len(speech_segments),
            "log_probabilities": [float(segment.avg_logprob) for segment in speech_segments],
            "no_speech_probabilities": [float(segment.no_speech_prob) for segment in speech_segments],
            "beam_size": beam_size,
            "vad_filter": vad_filter,
        }

    def assess_asr_reliability(self, result: Mapping) -> dict:
        normalized_claim = self.preprocess(result["raw_transcription"]) or ""
        valid, validation_reason = validate_arabic_claim(normalized_claim)
        log_probs = result["log_probabilities"]
        no_speech_probs = result["no_speech_probabilities"]
        reasons = []
        if not valid:
            reasons.append(validation_reason)
        minimum_logprob = None
        maximum_no_speech = None
        valid_scores = (
            bool(log_probs)
            and bool(no_speech_probs)
            and len(log_probs) == len(no_speech_probs)
            and all(math.isfinite(value) for value in log_probs + no_speech_probs)
            and all(0.0 <= value <= 1.0 for value in no_speech_probs)
        )
        if not valid_scores:
            reasons.append("Valid ASR reliability scores unavailable.")
        else:
            minimum_logprob = min(log_probs)
            maximum_no_speech = max(no_speech_probs)
            if minimum_logprob < self.input_config["minimum_log_probability"]:
                reasons.append("Low segment log probability.")
            if maximum_no_speech > self.input_config["maximum_no_speech_probability"]:
                reasons.append("High no-speech probability.")
        reliable = len(reasons) == 0
        return {
            "normalized_claim": normalized_claim,
            "reliable": reliable,
            "minimum_log_probability": minimum_logprob,
            "maximum_no_speech_probability": maximum_no_speech,
            "reliability_status": "ACCEPTABLE" if reliable else "LOW_RELIABILITY",
            "reasons": reasons,
        }

    def run_input_agent(self, user_input: object, *, decoder=_DEFAULT_CALLBACK, transcriber=_DEFAULT_CALLBACK) -> dict:
        start_time = time.perf_counter()
        execution_trace = []
        metadata = {"asr_attempts": [], "recovery_triggered": False}
        message_id = str(uuid4())
        input_type = (
            recognize_input_type(user_input, audio_formats=self.audio_formats)
            if self._recognize is None else self._recognize(user_input)
        )
        execution_trace.append({"action": "RECOGNIZE_INPUT", "result": input_type})

        def finish(status, claim, reason):
            ready = status == "READY"
            execution_trace.append({
                "action": "PREPARE_HANDOFF" if ready else "STOP_PROCESSING",
                "result": status,
            })
            return {
                "schema_version": "1.0",
                "message_id": message_id,
                "agent": "INPUT_AND_DATA_AGENT",
                "input_type": input_type,
                "status": status,
                "claim": claim if ready else None,
                "next_agent": "CLAIM_VERIFICATION_AGENT" if ready else None,
                "reason": reason,
                "metadata": metadata,
                "execution_trace": execution_trace,
                "processing_time_seconds": round(time.perf_counter() - start_time, 4),
            }

        if input_type in {"INVALID", "UNSUPPORTED_FILE"}:
            return finish("INVALID_INPUT", None, "Empty, invalid or unsupported input.")
        if input_type == "TEXT":
            execution_trace.append({"action": "SELECT_TOOL", "tool": "ARABIC_PREPROCESSING"})
            normalized_claim = self.preprocess(user_input) or ""
            valid, reason = validate_arabic_claim(normalized_claim)
            execution_trace.append({"action": "VALIDATE_CLAIM", "passed": valid})
            if not valid:
                return finish("INVALID_INPUT", None, reason)
            return finish("READY", normalized_claim, "Arabic text processed successfully.")

        import numpy as np

        if decoder is _DEFAULT_CALLBACK:
            decoder = self.decode_arabic_audio
        if transcriber is _DEFAULT_CALLBACK:
            transcriber = self.agent_transcribe_attempt
        config = self.input_config
        execution_trace.append({"action": "SELECT_TOOL", "tool": "WHISPER_ASR"})
        audio_path = Path(user_input)
        try:
            if audio_path.suffix.lower() not in self.audio_formats:
                return finish("INVALID_INPUT", None, "Unsupported audio format.")
            if not audio_path.is_file():
                return finish("INVALID_INPUT", None, "Audio file does not exist.")
            file_size = audio_path.stat().st_size
            if file_size == 0:
                return finish("INVALID_INPUT", None, "Audio file is empty.")
            if file_size > config["maximum_audio_size_mb"] * 1024 * 1024:
                return finish("INVALID_INPUT", None, "Audio file exceeds the size limit.")
            metadata["audio_file"] = audio_path.name
            waveform = np.asarray(decoder(audio_path), dtype=np.float32)
            execution_trace.append({"action": "DECODE_AUDIO", "result": "SUCCESS"})
        except Exception as error:
            metadata["error_type"] = type(error).__name__
            return finish("PROCESSING_ERROR", None, "Audio decoding failed.")

        if waveform.ndim != 1 or waveform.size == 0 or not np.isfinite(waveform).all():
            return finish("INVALID_INPUT", None, "Invalid decoded audio.")
        duration = float(waveform.size / self.sample_rate)
        audio_rms = float(np.sqrt(np.mean(waveform.astype(np.float64) ** 2)))
        metadata["audio_duration_seconds"] = duration
        metadata["audio_rms"] = audio_rms
        if duration < config["minimum_audio_duration"] or duration > config["maximum_audio_duration"]:
            return finish("INVALID_INPUT", None, "Audio duration is outside allowed limits.")
        if audio_rms < config["minimum_audio_rms"]:
            return finish("INVALID_INPUT", None, "Audio is silent or too quiet.")
        execution_trace.append({"action": "VALIDATE_AUDIO", "result": "PASSED"})

        for attempt_number in range(1, config["maximum_attempts"] + 1):
            recovery = attempt_number > 1
            beam_size = config["recovery_beam_size" if recovery else "initial_beam_size"]
            if recovery:
                metadata["recovery_triggered"] = True
                execution_trace.append({"action": "RECOVER_TRANSCRIPTION", "strategy": "LARGER_BEAM_AND_VAD"})
            try:
                transcription = transcriber(waveform, beam_size=beam_size, vad_filter=recovery)
                assessment = self.assess_asr_reliability(transcription)
            except Exception as error:
                metadata["asr_attempts"].append({
                    "attempt": attempt_number, "error_type": type(error).__name__, "reliable": False,
                })
                execution_trace.append({"action": "ASR_TOOL_ERROR", "attempt": attempt_number})
                continue
            metadata["asr_attempts"].append({"attempt": attempt_number, **transcription, **assessment})
            execution_trace.append({
                "action": "ASSESS_TRANSCRIPTION",
                "attempt": attempt_number,
                "result": assessment["reliability_status"],
            })
            if assessment["reliable"]:
                metadata["selected_attempt"] = attempt_number
                return finish("READY", assessment["normalized_claim"], "Transcription passed reliability checks.")

        if not any("raw_transcription" in attempt for attempt in metadata["asr_attempts"]):
            return finish("PROCESSING_ERROR", None, "ASR failed during all attempts.")
        return finish("NEEDS_REVIEW", None, "Transcription remains uncertain. User confirmation or new audio is required.")

    def run_input_agent_v2(self, user_input: object, **kwargs) -> dict:
        result = self.run_input_agent(user_input, **kwargs)
        metadata = result["metadata"]
        metadata["confirmation_required"] = False
        metadata["user_confirmed"] = False
        if result["input_type"] != "AUDIO":
            return result
        if result["status"] == "READY":
            metadata["proposed_claim"] = result["claim"]
            metadata["confirmation_required"] = True
            metadata["previous_status"] = "READY"
            result["status"] = "NEEDS_CONFIRMATION"
            result["claim"] = None
            result["next_agent"] = None
            result["reason"] = "Confirm or correct the transcription before claim verification."
            result["execution_trace"].append({"action": "REQUIRE_USER_CONFIRMATION", "result": "HANDOFF_BLOCKED"})
        elif result["status"] == "NEEDS_REVIEW":
            available_transcripts = [
                attempt.get("normalized_claim")
                for attempt in metadata["asr_attempts"]
                if attempt.get("normalized_claim")
            ]
            metadata["proposed_claim"] = available_transcripts[-1] if available_transcripts else None
            metadata["confirmation_required"] = True
        return result

    def confirm_audio_claim(self, agent_message: dict, confirmed_text: object) -> dict:
        result = copy.deepcopy(agent_message)
        if result["input_type"] != "AUDIO":
            raise ValueError("Confirmation requires an audio input.")
        if result["status"] not in {"NEEDS_CONFIRMATION", "NEEDS_REVIEW"}:
            raise ValueError("The message is not awaiting confirmation.")
        normalized_text = self.preprocess(confirmed_text) if isinstance(confirmed_text, str) else ""
        valid, reason = validate_arabic_claim(normalized_text)
        if not valid:
            result["claim"] = None
            result["next_agent"] = None
            result["reason"] = reason
            result["execution_trace"].append({"action": "VALIDATE_CONFIRMED_TEXT", "result": "FAILED"})
            return result
        metadata = result["metadata"]
        metadata["user_confirmed"] = True
        metadata["confirmation_required"] = False
        metadata["transcription_corrected"] = normalized_text != metadata.get("proposed_claim")
        result["status"] = "READY"
        result["claim"] = normalized_text
        result["next_agent"] = "CLAIM_VERIFICATION_AGENT"
        result["reason"] = "User-confirmed Arabic claim is ready for verification."
        result["execution_trace"].append({"action": "USER_CONFIRMED_CLAIM", "result": "SUCCESS"})
        result["execution_trace"].append({"action": "AUTHORIZE_HANDOFF", "result": "READY"})
        return result

    def load_deployment_gpu_model(self):
        if self.deployment_gpu_model is None:
            if not self.gpu_available:
                raise RuntimeError("GPU unavailable.")
            from faster_whisper import WhisperModel

            model = WhisperModel(
                self.primary_model, device="cuda", compute_type="float16", local_files_only=True
            )
            assert model.model.device == "cuda"
            assert model.model.compute_type == "float16"
            self.deployment_gpu_model = model
        return self.deployment_gpu_model

    def release_deployment_gpu_model(self) -> None:
        self.deployment_gpu_model = None
        gc.collect()

    def make_deployment_transcriber(self, force_cpu: bool = False, gpu_loader=None):
        default_loader = self.load_deployment_gpu_model
        uses_default_loader = (
            gpu_loader is None
            or gpu_loader is default_loader
            or (
                isinstance(gpu_loader, MethodType)
                and isinstance(default_loader, MethodType)
                and gpu_loader.__self__ is default_loader.__self__
                and gpu_loader.__func__ is default_loader.__func__
            )
        )
        if gpu_loader is None:
            gpu_loader = default_loader
        state = {
            "gpu_disabled": force_cpu or not self.gpu_available,
            "fallback_reason": (
                "CPU_MODE_REQUESTED" if force_cpu else "GPU_UNAVAILABLE" if not self.gpu_available else None
            ),
            "fallback_events": [],
        }

        def transcribe(waveform, beam_size, vad_filter):
            if not state["gpu_disabled"]:
                try:
                    model = gpu_loader()
                    result = self.transcribe_with_deployment_gpu(model, waveform, beam_size, vad_filter)
                    result.update({
                        "asr_model": "large-v3",
                        "asr_device": "cuda",
                        "asr_compute_type": "float16",
                        "hardware_fallback_used": False,
                        "fallback_reason": None,
                    })
                    return result
                except Exception as error:
                    state["gpu_disabled"] = True
                    state["fallback_reason"] = "GPU_ERROR:" + type(error).__name__
                    state["fallback_events"].append(state["fallback_reason"])
                    if uses_default_loader:
                        self.release_deployment_gpu_model()

            result = self.agent_transcribe_attempt(waveform, beam_size=beam_size, vad_filter=vad_filter)
            result.update({
                "asr_model": "small",
                "asr_device": "cpu",
                "asr_compute_type": self._require_cpu_model().model.compute_type,
                "hardware_fallback_used": not force_cpu,
                "fallback_reason": state["fallback_reason"],
            })
            return result

        setattr(transcribe, "backend_state", state)
        return transcribe

    def run_input_agent_v3(
        self, user_input: object, *, force_cpu: bool = False, decoder=_DEFAULT_CALLBACK, transcriber=None
    ) -> dict:
        if transcriber is None:
            transcriber = self.make_deployment_transcriber(force_cpu=force_cpu)
        result = self.run_input_agent_v2(user_input, decoder=decoder, transcriber=transcriber)
        metadata = result["metadata"]
        metadata["agent_implementation_version"] = "3.0"
        attempts = metadata["asr_attempts"]
        selected_number = metadata.get("selected_attempt")
        selected = next((attempt for attempt in attempts if attempt.get("attempt") == selected_number), None)
        if selected is None and metadata.get("proposed_claim"):
            selected = next(
                (attempt for attempt in reversed(attempts) if attempt.get("normalized_claim") == metadata["proposed_claim"]),
                None,
            )
        metadata["selected_asr_backend"] = {
            "model": selected.get("asr_model"),
            "device": selected.get("asr_device"),
            "compute_type": selected.get("asr_compute_type"),
        } if selected is not None else None
        backend_state = getattr(transcriber, "backend_state", {})
        metadata["hardware_fallback_events"] = list(backend_state.get("fallback_events", []))
        metadata["hardware_fallback_used"] = (
            bool(metadata["hardware_fallback_events"])
            or any(attempt.get("hardware_fallback_used", False) for attempt in attempts)
        )
        if result["input_type"] == "AUDIO":
            assert result["status"] != "READY"
            assert result["claim"] is None
            assert result["next_agent"] is None
        return result
