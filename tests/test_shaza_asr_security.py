"""Mock-only security checks of Shaza's actual notebook speech implementation."""

import ast
import hashlib
import sys
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np

import safety_policy
from notebook_source import read_notebook_sources, replace_notebook_sources
from tests import test_safety_policy as policy_fixtures


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = (
    "Arabic_Misinformation_Agentic_Pipeline_overnight.ipynb",
    "Data_and_Speech_Pipeline_Reorganized_110_cells.ipynb",
)
OPERATION = "shaza.asr"
RUN_ID = "synthetic-shaza-asr"
CLAIM = "\u0647\u0630\u0627 \u062e\u0628\u0631 \u0635\u062d\u064a\u062d"
ADAPTERS = (
    "e273566c", "a952f79c", "5b954820", "f99bb1a5", "ab8c7fb3", "b20757a6",
    "d41db457", "582b00cc", "a1bf5209", "294cca73", "5f20ac14", "eb7baef4",
    "5e30a67b", "a5a6cefa", "b1914d8d", "b4fccad7", "mig-shaza-input-agent",
    "agentic-shaza-autonomous",
)


class ShazaASRSecurityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources = {
            name: {
                cell.cell_id: cell.source
                for cell in read_notebook_sources(ROOT / name)
            }
            for name in NOTEBOOKS
        }

    def setUp(self):
        self.fixture = policy_fixtures.SafetyPolicyTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        default_policy = patch.object(safety_policy, "_DEFAULT_POLICY", self.fixture.policy)
        default_policy.start()
        self.addCleanup(default_policy.stop)
        self.audio = self.fixture.root / "synthetic-request.wav"
        self.audio.write_bytes(b"synthetic fixture, not actual encoded audio")
        self.waveform = np.full(16000, 0.1, dtype=np.float32)

    def load(self, name):
        cells = self.sources[name]
        namespace = {
            "__name__": "_shaza_notebook_synthetic",
            "preprocess_arabic_text": Mock(side_effect=lambda text: str(text).strip()),
            "warnings": warnings,
        }
        constants = {
            "ASR_MODEL_SIZE", "ASR_DEVICE", "ASR_COMPUTE_TYPE", "ASR_LANGUAGE",
            "ASR_SAMPLE_RATE", "SUPPORTED_AUDIO_FORMATS", "INPUT_AGENT_CONFIG",
            "DEPLOYMENT_ASR_CONFIG",
        }
        for node in ast.parse(cells["020bb03e"]).body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in constants:
                        namespace[target.id] = ast.literal_eval(node.value)
        for cell_id in ("mig-speech-pipeline", *ADAPTERS):
            if cell_id in cells:
                exec(compile(cells[cell_id], f"{name}:{cell_id}", "exec"), namespace)
        return namespace

    def authorize(self):
        grant = self.fixture._grant(mode="MODEL_INFERENCE", run_id=RUN_ID)
        grant["operation_id"] = OPERATION
        self.fixture._write_registry([grant])
        return safety_policy.authorized_run(
            "MODEL_INFERENCE", run_id=RUN_ID, operation_id=OPERATION
        )

    def revoke(self):
        self.fixture._write_registry([], revoked=("synthetic-authorization",))

    @staticmethod
    def model():
        model = Mock()
        model.model = SimpleNamespace(device="cuda", compute_type="float16")
        segment = SimpleNamespace(text=CLAIM, avg_logprob=-0.2, no_speech_prob=0.01)
        model.transcribe.return_value = ([segment], SimpleNamespace(language="ar"))
        return model

    @staticmethod
    def fake_whisper(loader):
        module = ModuleType("faster_whisper")
        module.WhisperModel = loader
        return patch.dict(sys.modules, {"faster_whisper": module})

    def test_unauthorized_direct_model_loading_stops_before_constructor(self):
        for name in NOTEBOOKS:
            with self.subTest(notebook=name):
                ns = self.load(name)
                loader = Mock()
                pipeline = ns["_speech_pipeline"]
                pipeline.gpu_available = True
                getter = pipeline._get_cpu_model = Mock()
                with self.fake_whisper(loader):
                    for call in (
                        lambda: ns["load_local_cpu_model"]("small", device="cpu", compute_type="int8"),
                        pipeline.load_deployment_gpu_model,
                        pipeline._require_cpu_model,
                        ns["initialize_speech"],
                    ):
                        with self.assertRaises(safety_policy.SafetyViolation):
                            call()
                loader.assert_not_called()
                getter.assert_not_called()
                ns["asr_model"] = self.model()
                pipeline.deployment_gpu_model = self.model()
                for call in (ns["initialize_speech"], ns["require_speech_model"], pipeline.load_deployment_gpu_model):
                    with self.assertRaises(safety_policy.SafetyViolation):
                        call()

    def test_unauthorized_transcription_and_audio_preprocessing_are_blocked(self):
        for name in NOTEBOOKS:
            with self.subTest(notebook=name):
                ns = self.load(name)
                pipeline = ns["_speech_pipeline"]
                model = self.model()
                getter = pipeline._get_cpu_model = Mock(return_value=model)
                decoder = pipeline.decode_arabic_audio = Mock(return_value=self.waveform)
                for call in (
                    lambda: pipeline.transcribe_arabic_audio(self.audio),
                    lambda: pipeline.agent_transcribe_attempt(self.waveform, 5, False),
                    lambda: pipeline.transcribe_with_deployment_gpu(model, self.waveform, 5, False),
                    lambda: pipeline._describe_transcription([], SimpleNamespace(language="ar"), 5, False),
                    lambda: pipeline.assess_asr_reliability({}),
                ):
                    with self.assertRaises(safety_policy.SafetyViolation):
                        call()
                decoder.assert_not_called()
                getter.assert_not_called()
                model.transcribe.assert_not_called()
                ns["preprocess_arabic_text"].assert_not_called()
                with patch.object(Path, "is_file", side_effect=AssertionError("Unauthorized audio access")):
                    with self.assertRaises(safety_policy.SafetyViolation):
                        ns["SpeechPipeline"].decode_arabic_audio(pipeline, self.audio)

    def test_notebook_adapters_and_indirect_calls_cannot_bypass(self):
        for name in NOTEBOOKS:
            with self.subTest(notebook=name):
                ns = self.load(name)
                pipeline = ns["_speech_pipeline"]
                getter = pipeline._get_cpu_model = Mock()
                decoder = Mock(return_value=self.waveform)
                transcriber = Mock()
                calls = [
                    lambda: ns["decode_arabic_audio"](self.audio),
                    lambda: ns["transcribe_arabic_audio"](self.audio),
                    lambda: ns["agent_transcribe_attempt"](self.waveform, 5, False),
                    ns["load_deployment_gpu_model"],
                    lambda: ns["transcribe_with_deployment_gpu"](self.model(), self.waveform, 5, False),
                ]
                for function in ("run_input_agent", "run_input_agent_v2", "run_input_agent_v3", "run_input_agent_autonomous"):
                    if function in ns:
                        calls.append(lambda function=function: ns[function](
                            self.audio, decoder=decoder, transcriber=transcriber
                        ))
                calls.append(lambda: ns["_notebook_shaza"].process(
                    self.audio, decoder=decoder, transcriber=transcriber
                ))
                if hasattr(ns["_notebook_shaza"], "process_autonomous"):
                    calls.append(lambda: ns["_notebook_shaza"].process_autonomous(
                        self.audio, decoder=decoder, transcriber=transcriber
                    ))
                for call in calls:
                    with self.assertRaises(safety_policy.SafetyViolation):
                        call()
                for force_cpu in (False, True):
                    gpu_loader = Mock()
                    closure = ns["make_deployment_transcriber"](force_cpu=force_cpu, gpu_loader=gpu_loader)
                    with self.assertRaises(safety_policy.SafetyViolation):
                        closure(self.waveform, 5, False)
                    gpu_loader.assert_not_called()
                getter.assert_not_called()
                decoder.assert_not_called()
                transcriber.assert_not_called()

    def test_missing_invalid_expired_and_revoked_grants_fail_closed(self):
        for name in NOTEBOOKS:
            ns = self.load(name)
            loader = Mock()
            base = self.fixture._grant(mode="MODEL_INFERENCE", run_id=RUN_ID)
            base["operation_id"] = OPERATION
            cases = (
                ("missing", [], ()),
                ("expired", [dict(base, expires_at_utc=(datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat())], ()),
                ("wrong_scope", [dict(base, data_scope=["unapproved"])], ()),
                ("stale_inputs", [dict(base, input_sha256={})], ()),
                ("invalid_operation", [dict(base, operation_id="invalid operation")], ()),
                ("revoked", [base], (base["authorization_id"],)),
            )
            with self.fake_whisper(loader):
                for case, grants, revoked in cases:
                    with self.subTest(notebook=name, case=case):
                        self.fixture._write_registry(grants, revoked)
                        with self.assertRaises(safety_policy.SafetyViolation):
                            with safety_policy.authorized_run("MODEL_INFERENCE", run_id=RUN_ID, operation_id=OPERATION):
                                ns["load_local_cpu_model"]("small", device="cpu", compute_type="int8")
                self.fixture.registry.unlink()
                with self.assertRaises(safety_policy.SafetyViolation):
                    with safety_policy.authorized_run("MODEL_INFERENCE", run_id=RUN_ID, operation_id=OPERATION):
                        ns["initialize_speech"]()
            loader.assert_not_called()

    def test_active_wrong_mode_or_operation_does_not_authorize_asr(self):
        for name in NOTEBOOKS:
            for mode, operation in (("MODEL_TRAINING", OPERATION), ("MODEL_INFERENCE", "different.operation")):
                with self.subTest(notebook=name, mode=mode, operation=operation):
                    ns = self.load(name)
                    grant = self.fixture._grant(mode=mode, run_id=RUN_ID)
                    grant["operation_id"] = operation
                    self.fixture._write_registry([grant])
                    loader = Mock()
                    with self.fake_whisper(loader):
                        with safety_policy.authorized_run(mode, run_id=RUN_ID, operation_id=operation):
                            with self.assertRaises(safety_policy.SafetyViolation):
                                ns["load_local_cpu_model"]("small", device="cpu", compute_type="int8")
                    loader.assert_not_called()

    def test_revocation_after_cpu_getter_or_decoder_stops_before_inference(self):
        for name in NOTEBOOKS:
            with self.subTest(notebook=name):
                ns = self.load(name)
                pipeline = ns["_speech_pipeline"]
                model = self.model()

                def revoked_getter():
                    self.revoke()
                    return model

                pipeline._get_cpu_model = Mock(side_effect=revoked_getter)
                with self.authorize():
                    with self.assertRaises(safety_policy.SafetyViolation):
                        pipeline.agent_transcribe_attempt(self.waveform, 5, False)
                model.transcribe.assert_not_called()

                def revoked_decoder(path):
                    self.revoke()
                    return self.waveform

                transcriber = Mock()
                with self.authorize():
                    with self.assertRaises(safety_policy.SafetyViolation):
                        ns["run_input_agent"](self.audio, decoder=revoked_decoder, transcriber=transcriber)
                transcriber.assert_not_called()

    def test_revocation_is_not_swallowed_as_recovery_or_gpu_fallback(self):
        for name in NOTEBOOKS:
            with self.subTest(notebook=name):
                ns = self.load(name)
                pipeline = ns["_speech_pipeline"]
                pipeline.gpu_available = True
                model = self.model()

                def revoked_loader():
                    self.revoke()
                    return model

                cpu_fallback = pipeline.agent_transcribe_attempt = Mock()
                closure = pipeline.make_deployment_transcriber(gpu_loader=revoked_loader)
                with self.authorize():
                    with self.assertRaises(safety_policy.SafetyViolation):
                        closure(self.waveform, 5, False)
                model.transcribe.assert_not_called()
                cpu_fallback.assert_not_called()
                self.assertFalse(closure.backend_state["gpu_disabled"])
                self.assertEqual(closure.backend_state["fallback_events"], [])

                def revoked_transcriber(*args, **kwargs):
                    self.revoke()
                    return {"raw_transcription": CLAIM, "log_probabilities": [-0.2], "no_speech_probabilities": [0.01]}

                transcriber = Mock(side_effect=revoked_transcriber)
                with self.authorize():
                    with self.assertRaises(safety_policy.SafetyViolation):
                        ns["run_input_agent"](self.audio, decoder=Mock(return_value=self.waveform), transcriber=transcriber)
                self.assertEqual(transcriber.call_count, 1)
                ns["asr_model"] = model
                ns["configure_asr_gpu"] = Mock(side_effect=safety_policy.SafetyViolation("Synthetic authorization denial"))
                with self.authorize():
                    with self.assertRaises(safety_policy.SafetyViolation):
                        ns["initialize_speech"](use_gpu=True)

    def test_revocation_blocks_lazy_segment_iteration(self):
        for name in NOTEBOOKS:
            for method in ("transcribe_arabic_audio", "agent_transcribe_attempt", "transcribe_with_deployment_gpu"):
                with self.subTest(notebook=name, method=method):
                    ns = self.load(name)
                    pipeline = ns["_speech_pipeline"]
                    iterated = Mock()

                    def segments():
                        iterated()
                        yield SimpleNamespace(text=CLAIM, avg_logprob=-0.2, no_speech_prob=0.01)

                    def revoked_transcribe(*args, **kwargs):
                        self.revoke()
                        return segments(), SimpleNamespace(language="ar")

                    model = self.model()
                    model.transcribe.side_effect = revoked_transcribe
                    pipeline._get_cpu_model = Mock(return_value=model)
                    pipeline.decode_arabic_audio = Mock(return_value=self.waveform)
                    calls = {
                        "transcribe_arabic_audio": lambda: pipeline.transcribe_arabic_audio(self.audio),
                        "agent_transcribe_attempt": lambda: pipeline.agent_transcribe_attempt(self.waveform, 5, False),
                        "transcribe_with_deployment_gpu": lambda: pipeline.transcribe_with_deployment_gpu(model, self.waveform, 5, False),
                    }
                    with self.authorize():
                        with self.assertRaises(safety_policy.SafetyViolation):
                            calls[method]()
                    model.transcribe.assert_called_once()
                    iterated.assert_not_called()

    def test_authorized_loader_and_cached_initializer_preserve_model_selection(self):
        for name in NOTEBOOKS:
            with self.subTest(notebook=name):
                ns = self.load(name)
                model = self.model()
                loader = Mock(return_value=model)
                with self.fake_whisper(loader), self.authorize():
                    self.assertIs(ns["initialize_speech"](), model)
                    self.assertIs(ns["initialize_speech"](), model)
                    self.assertIs(ns["require_speech_model"](), model)
                    loader.assert_called_once_with("small", device="cpu", compute_type="int8", local_files_only=True)
                    loader.reset_mock()
                    ns["_speech_pipeline"].gpu_available = True
                    self.assertIs(ns["_speech_pipeline"].load_deployment_gpu_model(), model)
                    loader.assert_called_once_with("large-v3", device="cuda", compute_type="float16", local_files_only=True)

    def test_authorized_transcription_preserves_arguments_and_output(self):
        for name in NOTEBOOKS:
            with self.subTest(notebook=name):
                ns = self.load(name)
                pipeline = ns["_speech_pipeline"]
                model = self.model()
                pipeline._get_cpu_model = Mock(return_value=model)
                pipeline.decode_arabic_audio = Mock(return_value=self.waveform)
                ns["time"] = SimpleNamespace(perf_counter=Mock(side_effect=(10.0, 10.5)))
                with self.authorize():
                    result = ns["transcribe_arabic_audio"](self.audio)
                self.assertIs(model.transcribe.call_args.args[0], self.waveform)
                self.assertEqual(model.transcribe.call_args.kwargs, {
                    "language": "ar", "task": "transcribe", "beam_size": 5,
                    "condition_on_previous_text": False, "temperature": 0.0,
                })
                self.assertEqual(result, {
                    "audio_file": self.audio.name, "language": "ar", "raw_transcription": CLAIM,
                    "normalized_claim": CLAIM, "audio_duration_seconds": 1.0,
                    "processing_time_seconds": 0.5, "real_time_factor": 0.5, "segments": 1,
                    "sampling_rate": 16000, "audio_channels": 1,
                    "audio_decoding_method": "PyAV direct decoding", "transcription_successful": True,
                })
                model.transcribe.reset_mock()
                pipeline.gpu_available = True
                closure = pipeline.make_deployment_transcriber(gpu_loader=Mock(return_value=model))
                with self.authorize():
                    gpu_result = closure(self.waveform, 10, True)
                self.assertEqual(model.transcribe.call_args.kwargs, {
                    "language": "ar", "task": "transcribe", "beam_size": 10,
                    "temperature": 0.0, "condition_on_previous_text": False, "vad_filter": True,
                })
                self.assertEqual(gpu_result["raw_transcription"], CLAIM)
                self.assertEqual(gpu_result["asr_model"], "large-v3")
                self.assertEqual(gpu_result["asr_device"], "cuda")
                self.assertFalse(gpu_result["hardware_fallback_used"])

    def test_authorized_audio_preprocessing_preserves_decoder_contract(self):
        for name in NOTEBOOKS:
            with self.subTest(notebook=name):
                ns = self.load(name)
                frame = object()
                converted = SimpleNamespace(to_ndarray=Mock(return_value=self.waveform[:8000].reshape(1, -1)))
                resampler = Mock()
                resampler.resample.side_effect = ([converted], [converted])
                container = MagicMock()
                container.__enter__.return_value = container
                container.streams.audio = [object()]
                container.decode.return_value = [frame]
                av = ModuleType("av")
                av.open = Mock(return_value=container)
                constructor = Mock(return_value=resampler)
                av.audio = SimpleNamespace(resampler=SimpleNamespace(AudioResampler=constructor))
                with patch.dict(sys.modules, {"av": av}), self.authorize():
                    waveform = ns["_speech_pipeline"].decode_arabic_audio(self.audio)
                constructor.assert_called_once_with(format="fltp", layout="mono", rate=16000)
                av.open.assert_called_once_with(str(self.audio), mode="r")
                container.decode.assert_called_once_with(audio=0)
                self.assertEqual([call.args for call in resampler.resample.call_args_list], [(frame,), (None,)])
                self.assertEqual(waveform.dtype, np.dtype(np.float32))
                self.assertEqual(waveform.shape, (16000,))
                np.testing.assert_array_equal(waveform, self.waveform)

    def test_authorized_recovery_and_hardware_fallback_preserve_behavior(self):
        for name in NOTEBOOKS:
            with self.subTest(notebook=name):
                ns = self.load(name)
                pipeline = ns["_speech_pipeline"]
                low = {"raw_transcription": CLAIM, "log_probabilities": [-2.0], "no_speech_probabilities": [0.01]}
                good = {**low, "log_probabilities": [-0.2]}
                transcriber = Mock(side_effect=(low, good))
                with self.authorize():
                    result = ns["run_input_agent"](self.audio, decoder=Mock(return_value=self.waveform), transcriber=transcriber)
                self.assertEqual(result["status"], "READY")
                self.assertEqual(result["claim"], CLAIM)
                self.assertEqual(result["metadata"]["selected_attempt"], 2)
                self.assertTrue(result["metadata"]["recovery_triggered"])
                self.assertEqual([call.kwargs for call in transcriber.call_args_list], [
                    {"beam_size": 5, "vad_filter": False},
                    {"beam_size": 10, "vad_filter": True},
                ])
                model = self.model()
                pipeline._get_cpu_model = Mock(return_value=model)
                pipeline.gpu_available = True
                closure = pipeline.make_deployment_transcriber(gpu_loader=Mock(side_effect=RuntimeError("synthetic GPU failure")))
                with self.authorize():
                    fallback = closure(self.waveform, 5, False)
                self.assertEqual(fallback["asr_model"], "small")
                self.assertEqual(fallback["asr_device"], "cpu")
                self.assertTrue(fallback["hardware_fallback_used"])
                self.assertEqual(closure.backend_state["fallback_events"], ["GPU_ERROR:RuntimeError"])

    def test_text_only_routes_remain_model_free_without_authorization(self):
        for name in NOTEBOOKS:
            with self.subTest(notebook=name):
                ns = self.load(name)
                getter = ns["_speech_pipeline"]._get_cpu_model = Mock(side_effect=AssertionError("Text must not load ASR"))
                for function in ("run_input_agent", "run_input_agent_v2", "run_input_agent_v3", "run_input_agent_autonomous"):
                    if function in ns:
                        result = ns[function](CLAIM)
                        self.assertEqual(result["status"], "READY")
                        self.assertEqual(result["claim"], CLAIM)
                getter.assert_not_called()

    def test_source_edits_preserve_actual_notebook_saved_output_bytes(self):
        for name in NOTEBOOKS:
            with self.subTest(notebook=name):
                original_path = ROOT / name
                original = original_path.read_bytes()
                path = self.fixture.root / name
                path.write_bytes(original)
                cell = next(cell for cell in read_notebook_sources(path) if cell.cell_id == "mig-speech-pipeline")
                before = original[:cell.start] + original[cell.end:]
                replace_notebook_sources(path, {"mig-speech-pipeline": cell.source + "\n"})
                updated = path.read_bytes()
                updated_cell = next(cell for cell in read_notebook_sources(path) if cell.cell_id == "mig-speech-pipeline")
                after = updated[:updated_cell.start] + updated[updated_cell.end:]
                self.assertEqual(before, after)
                self.assertEqual(hashlib.sha256(original_path.read_bytes()).digest(), hashlib.sha256(original).digest())


if __name__ == "__main__":
    unittest.main()
