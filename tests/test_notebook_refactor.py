"""Synthetic speech regressions for notebook definitions; no actual models are run."""

import ast
import copy
import gc
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import pandas as pd

from notebook_test_support import CORE_CELLS, NOTEBOOK, ROOT, load_notebook, sources


speech = load_notebook(*CORE_CELLS, "mig-speech-pipeline")
BASELINE = os.environ.get("HANEEN_SPEECH_BASELINE")
CLAIM = "\u0627\u0644\u0642\u0627\u0647\u0631\u0629 \u0639\u0627\u0635\u0645\u0629 \u0645\u0635\u0631"
CORRECTION = "\u0628\u063a\u062f\u0627\u062f \u0639\u0627\u0635\u0645\u0629 \u0627\u0644\u0639\u0631\u0627\u0642"
HANDOFF = "CLAIM_VERIFICATION_AGENT"


def transcript(score=-0.2):
    return {
        "raw_transcription": CLAIM,
        "log_probabilities": [score],
        "no_speech_probabilities": [0.1],
    }


def fake_transcriber(**options):
    return Mock(backend_state={}, **options)


def fake_model(device, compute_type):
    model = Mock()
    model.model = SimpleNamespace(device=device, compute_type=compute_type)
    segments = [
        SimpleNamespace(text=f" {CLAIM} ", avg_logprob=-0.2, no_speech_prob=0.1),
        SimpleNamespace(text=" ", avg_logprob=-2.0, no_speech_prob=0.8),
    ]
    model.transcribe.side_effect = lambda *args, **kwargs: (iter(segments), SimpleNamespace(language="ar"))
    return model


class SpeechRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.preprocess = staticmethod(speech.preprocess_arabic_text)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.audio = Path(folder.name) / "synthetic.WAV"
        self.audio.write_bytes(b"synthetic; not a recording")
        self.waveform = np.full(8000, 0.1, dtype=np.float32)
        self.decoder = Mock(return_value=self.waveform)
        self.cpu = fake_model("cpu", "int8")
        self.pipeline = speech.SpeechPipeline(self.preprocess, get_cpu_model=lambda: self.cpu)

    def test_classifies_text_and_supported_audio_formats(self):
        self.assertEqual(speech.recognize_input_type(CLAIM), "TEXT")
        for suffix in (".WAV", ".MP3", ".M4A", ".OGG", ".FLAC", ".WEBM"):
            path = self.audio.with_suffix(suffix)
            for value in (path, f" {path} "):
                with self.subTest(value=value):
                    self.assertEqual(speech.recognize_input_type(value), "AUDIO")

    def test_classifies_unsupported_file_paths(self):
        for value in (Path("sample.pdf"), "sample.pdf", r"C:\folder\sample", r".\sample"):
            with self.subTest(value=value):
                result = self.pipeline.run_input_agent(value, decoder=self.decoder)
                self.assertEqual((result["input_type"], result["status"]), ("UNSUPPORTED_FILE", "INVALID_INPUT"))
        self.decoder.assert_not_called()
        self.assertEqual(speech.recognize_input_type(Path("sample.pdf"), legacy_path_handling=True), "AUDIO")

    def test_rejects_empty_malformed_and_non_arabic_input(self):
        for value, input_type in ((None, "INVALID"), (" \t", "INVALID"), (b"x", "INVALID"),
                                  (12, "INVALID"), ("English only", "TEXT"), ("\u0645\u0635\u0631", "TEXT")):
            with self.subTest(value=value):
                result = self.pipeline.run_input_agent(value, decoder=self.decoder)
                self.assertEqual((result["status"], result["input_type"]), ("INVALID_INPUT", input_type))
                self.assertIsNone(result["next_agent"])
        self.assertEqual(self.pipeline.run_input_agent(self.audio.with_name("missing.wav"))["reason"],
                         "Audio file does not exist.")
        self.audio.write_bytes(b"")
        self.assertEqual(self.pipeline.run_input_agent(self.audio, decoder=self.decoder)["reason"],
                         "Audio file is empty.")
        self.decoder.assert_not_called()

    def test_decoded_audio_validation_blocks_transcription(self):
        transcriber = Mock()
        for waveform, reason in (
            ([], "Invalid decoded audio."),
            ([[0.2]], "Invalid decoded audio."),
            ([float("nan")], "Invalid decoded audio."),
            ([0.2], "Audio duration is outside allowed limits."),
            (np.zeros(8000), "Audio is silent or too quiet."),
        ):
            with self.subTest(reason=reason):
                result = self.pipeline.run_input_agent(self.audio, decoder=lambda _: waveform, transcriber=transcriber)
                self.assertEqual((result["status"], result["reason"]), ("INVALID_INPUT", reason))
        transcriber.assert_not_called()
        failure = self.pipeline.run_input_agent(self.audio, decoder=None)
        self.assertEqual((failure["status"], failure["metadata"]["error_type"]), ("PROCESSING_ERROR", "TypeError"))

    def test_decode_resamples_and_flushes_using_pyav_contract(self):
        resampler = Mock()
        frame = object()
        resampler.resample.side_effect = [
            [SimpleNamespace(to_ndarray=lambda: np.array([[0.2, 0.3]]))],
            [SimpleNamespace(to_ndarray=lambda: np.array([[0.4]]))],
        ]
        container = Mock(streams=SimpleNamespace(audio=[object()]))
        container.decode.return_value = iter([frame])
        audio_stream = Mock()
        audio_stream.__enter__ = Mock(return_value=container)
        audio_stream.__exit__ = Mock(return_value=False)
        fake_av = SimpleNamespace(
            audio=SimpleNamespace(resampler=SimpleNamespace(AudioResampler=Mock(return_value=resampler))),
            open=Mock(return_value=audio_stream),
        )
        with patch.dict(sys.modules, {"av": fake_av}):
            waveform = self.pipeline.decode_arabic_audio(self.audio)
            container.streams.audio = []
            with self.assertRaisesRegex(ValueError, "No audio stream"):
                self.pipeline.decode_arabic_audio(self.audio)
        np.testing.assert_array_equal(waveform, np.array([0.2, 0.3, 0.4], dtype=np.float32))
        self.assertTrue(waveform.flags.c_contiguous)
        self.assertEqual(resampler.resample.call_args_list, [call(frame), call(None)])
        fake_av.audio.resampler.AudioResampler.assert_called_with(format="fltp", layout="mono", rate=16000)
        fake_av.open.assert_called_with(str(self.audio), mode="r")
        container.decode.assert_called_once_with(audio=0)

    def test_v3_delegates_to_v2_and_base_and_blocks_audio_handoff(self):
        transcriber = fake_transcriber(return_value=transcript())
        with (
            patch.object(self.pipeline, "run_input_agent", wraps=self.pipeline.run_input_agent) as base,
            patch.object(self.pipeline, "run_input_agent_v2", wraps=self.pipeline.run_input_agent_v2) as v2,
        ):
            result = self.pipeline.run_input_agent_v3(self.audio, decoder=self.decoder, transcriber=transcriber)
        v2.assert_called_once_with(self.audio, decoder=self.decoder, transcriber=transcriber)
        base.assert_called_once_with(self.audio, decoder=self.decoder, transcriber=transcriber)
        transcriber.assert_called_once_with(self.waveform, beam_size=5, vad_filter=False)
        self.assertEqual(result["status"], "NEEDS_CONFIRMATION")
        self.assertEqual(result["metadata"]["proposed_claim"], CLAIM)
        self.assertEqual(result["metadata"]["agent_implementation_version"], "3.0")
        self.assertEqual((result["claim"], result["next_agent"]), (None, None))
        self.assertEqual(result["execution_trace"][-1],
                         {"action": "REQUIRE_USER_CONFIRMATION", "result": "HANDOFF_BLOCKED"})
        for agent in (self.pipeline.run_input_agent, self.pipeline.run_input_agent_v2, self.pipeline.run_input_agent_v3):
            text = agent(CLAIM, decoder=self.decoder, transcriber=transcriber)
            self.assertEqual((text["status"], text["claim"], text["next_agent"]), ("READY", CLAIM, HANDOFF))

    def test_retries_are_bounded_and_keep_original_beam_and_vad(self):
        transcriber = fake_transcriber(side_effect=[transcript(-1.5), transcript(-1.2)])
        result = self.pipeline.run_input_agent_v3(self.audio, decoder=self.decoder, transcriber=transcriber)
        self.assertEqual(transcriber.call_args_list, [
            call(self.waveform, beam_size=5, vad_filter=False),
            call(self.waveform, beam_size=10, vad_filter=True),
        ])
        self.assertEqual(result["status"], "NEEDS_REVIEW")
        self.assertEqual(result["metadata"]["proposed_claim"], CLAIM)
        self.assertTrue(result["metadata"]["recovery_triggered"])
        broken = Mock(side_effect=RuntimeError("mock ASR failure"))
        result = self.pipeline.run_input_agent(self.audio, decoder=self.decoder, transcriber=broken)
        self.assertEqual(broken.call_count, 2)
        self.assertEqual(result["status"], "PROCESSING_ERROR")
        self.assertEqual([a["error_type"] for a in result["metadata"]["asr_attempts"]],
                         ["RuntimeError", "RuntimeError"])

    def test_confirmation_is_explicit_and_does_not_mutate_input(self):
        waiting = self.pipeline.run_input_agent_v2(self.audio, decoder=self.decoder)
        original = copy.deepcopy(waiting)
        rejected = self.pipeline.confirm_audio_claim(waiting, "not Arabic")
        self.assertEqual((rejected["status"], rejected["next_agent"]), ("NEEDS_CONFIRMATION", None))
        confirmed = self.pipeline.confirm_audio_claim(waiting, CORRECTION)
        self.assertEqual((confirmed["status"], confirmed["claim"], confirmed["next_agent"]),
                         ("READY", CORRECTION, HANDOFF))
        self.assertTrue(confirmed["metadata"]["user_confirmed"])
        self.assertTrue(confirmed["metadata"]["transcription_corrected"])
        self.assertFalse(confirmed["metadata"]["confirmation_required"])
        self.assertEqual(waiting, original)
        with self.assertRaisesRegex(ValueError, "not awaiting confirmation"):
            self.pipeline.confirm_audio_claim(confirmed, CLAIM)
        with self.assertRaisesRegex(ValueError, "requires an audio input"):
            self.pipeline.confirm_audio_claim(self.pipeline.run_input_agent_v3(CLAIM), CLAIM)

    def test_deployment_fallback_releases_default_cache_and_disables_gpu_for_transcriber(self):
        gpu = fake_model("cuda", "float16")
        gpu.transcribe.side_effect = RuntimeError("mock CUDA failure")
        loader = Mock(return_value=gpu)
        self.pipeline.gpu_available = True
        with patch.dict(sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=loader)}):
            transcriber = self.pipeline.make_deployment_transcriber()
            loader.assert_not_called()
            result = self.pipeline.run_input_agent_v3(self.audio, decoder=self.decoder, transcriber=transcriber)
            second = transcriber(self.waveform, 10, True)
        loader.assert_called_once_with("large-v3", device="cuda", compute_type="float16", local_files_only=True)
        gpu.transcribe.assert_called_once()
        self.assertIsNone(self.pipeline.deployment_gpu_model)
        self.assertEqual(result["status"], "NEEDS_CONFIRMATION")
        self.assertIsNone(result["next_agent"])
        self.assertEqual(result["metadata"]["selected_asr_backend"],
                         {"model": "small", "device": "cpu", "compute_type": "int8"})
        self.assertEqual(result["metadata"]["hardware_fallback_events"], ["GPU_ERROR:RuntimeError"])
        self.assertTrue(result["metadata"]["hardware_fallback_used"])
        self.assertEqual(second["fallback_reason"], "GPU_ERROR:RuntimeError")
        self.assertEqual(self.cpu.transcribe.call_count, 2)

    def test_explicit_cpu_and_unavailable_gpu_have_distinct_metadata(self):
        gpu_loader = Mock()
        unavailable = self.pipeline.make_deployment_transcriber(gpu_loader=gpu_loader)
        result = unavailable(self.waveform, 5, False)
        self.assertEqual((result["fallback_reason"], result["hardware_fallback_used"]), ("GPU_UNAVAILABLE", True))
        self.pipeline.gpu_available = True
        forced = self.pipeline.make_deployment_transcriber(force_cpu=True, gpu_loader=gpu_loader)
        result = forced(self.waveform, 5, False)
        self.assertEqual((result["fallback_reason"], result["hardware_fallback_used"]), ("CPU_MODE_REQUESTED", False))
        gpu_loader.assert_not_called()
        self.cpu.transcribe.side_effect = RuntimeError("CPU failed")
        result = self.pipeline.run_input_agent_v3(self.audio, decoder=self.decoder, transcriber=forced)
        self.assertEqual((result["status"], result["next_agent"]), ("PROCESSING_ERROR", None))

    def test_gpu_success_keeps_cache_and_still_requires_confirmation(self):
        self.pipeline.gpu_available = True
        gpu = fake_model("cuda", "float16")
        loader = Mock(return_value=gpu)
        with patch.dict(sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=loader)}):
            result = self.pipeline.run_input_agent_v3(self.audio, decoder=self.decoder)
            self.assertIs(self.pipeline.load_deployment_gpu_model(), gpu)
            self.assertIs(self.pipeline.deployment_gpu_model, gpu)
        loader.assert_called_once()
        self.cpu.transcribe.assert_not_called()
        self.assertEqual(result["metadata"]["selected_asr_backend"],
                         {"model": "large-v3", "device": "cuda", "compute_type": "float16"})
        self.assertEqual((result["status"], result["next_agent"]), ("NEEDS_CONFIRMATION", None))

    def test_explicit_default_loader_releases_cache_but_custom_loader_does_not(self):
        self.pipeline.gpu_available = True
        cached_gpu = fake_model("cuda", "float16")
        cached_gpu.transcribe.side_effect = RuntimeError("mock CUDA failure")
        self.pipeline.deployment_gpu_model = cached_gpu
        custom = self.pipeline.make_deployment_transcriber(gpu_loader=Mock(side_effect=RuntimeError("custom failure")))
        self.assertEqual(custom(self.waveform, 5, False)["asr_device"], "cpu")
        self.assertIs(self.pipeline.deployment_gpu_model, cached_gpu)
        default = self.pipeline.make_deployment_transcriber(gpu_loader=self.pipeline.load_deployment_gpu_model)
        self.assertEqual(default(self.waveform, 5, False)["asr_device"], "cpu")
        self.assertIsNone(self.pipeline.deployment_gpu_model)

    def test_cpu_model_init_is_explicit_and_cache_only(self):
        loader = Mock(return_value=self.cpu)
        with patch.dict(sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=loader)}):
            self.assertIs(speech.load_local_cpu_model("small", device="cpu", compute_type="int8"), self.cpu)
        loader.assert_called_once_with("small", device="cpu", compute_type="int8", local_files_only=True)
        ctranslate2 = SimpleNamespace(get_cuda_device_count=Mock(return_value=0), get_supported_compute_types=Mock())
        with patch.dict(sys.modules, {"ctranslate2": ctranslate2}):
            self.assertFalse(speech.configure_asr_gpu())
        ctranslate2.get_supported_compute_types.assert_not_called()

    def test_evaluation_and_recovery_punctuation_remain_distinct(self):
        text = f" {CLAIM}\u060cFoo-BAR   20% "
        self.assertEqual(self.pipeline.normalize_asr_evaluation(text), f"{CLAIM}foobar 20")
        self.assertEqual(self.pipeline.recovery_normalize_words(text), CLAIM.split() + ["foo", "bar", "20"])
        self.assertEqual(self.pipeline.calculate_recovery_wer(CLAIM, ""), 100.0)
        self.assertIsNone(self.pipeline.calculate_recovery_wer(None, CLAIM))

    def test_speech_definitions_have_no_optional_runtime_or_io_side_effects(self):
        probe = r"""
import ast
import os
import sys

source, formats, config = sys.argv[1:]
namespace = {"SUPPORTED_AUDIO_FORMATS": set(ast.literal_eval(formats)),
             "INPUT_AGENT_CONFIG": ast.literal_eval(config)}
blocked = {"av", "ctranslate2", "datasets", "faster_whisper", "huggingface_hub", "IPython", "numpy", "torch"}

def audit(event, args):
    if event == "import" and args[0].split(".")[0] in blocked:
        raise AssertionError(args[0])
    if event == "open" and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
        raise AssertionError(event)
    if event in {"ctypes.dlopen", "os.mkdir", "os.remove", "os.rename", "os.add_dll_directory",
                 "socket.connect", "subprocess.Popen", "winsound.PlaySound"}:
        raise AssertionError(event)

code = compile(source, "<speech definitions>", "exec")
sys.addaudithook(audit)
exec(code, namespace)
assert set(sys.modules).isdisjoint(blocked)
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", probe, sources()["mig-speech-pipeline"],
             repr(sorted(speech.SUPPORTED_AUDIO_FORMATS)), repr(speech.INPUT_AGENT_CONFIG)],
            cwd=ROOT, capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipUnless(BASELINE, "Set HANEEN_SPEECH_BASELINE to compare with the pre-refactor notebook.")
class OriginalSpeechEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(BASELINE)
        cells = {cell["id"]: cell for cell in json.loads(path.read_bytes())["cells"]}
        preprocess_namespace = {"pd": pd, "re": re, "unicodedata": unicodedata}
        required = {"missing_placeholders", "arabic_presentation_pattern", "invisible_formatting_pattern",
                    "is_missing_value", "preprocess_arabic_text"}
        for cell in cells.values():
            if cell["cell_type"] != "code":
                continue
            for node in ast.parse("".join(cell["source"])).body:
                if (isinstance(node, ast.FunctionDef) and node.name in required
                        or isinstance(node, ast.Assign) and any(
                            isinstance(target, ast.Name) and target.id in required for target in node.targets)):
                    exec(compile(ast.Module(body=[node], type_ignores=[]), "<baseline preprocessing>", "exec"),
                         preprocess_namespace)
        cls.preprocess = staticmethod(preprocess_namespace["preprocess_arabic_text"])
        namespace = {
            "Path": Path, "re": re, "gc": gc, "copy": copy, "math": math, "unicodedata": unicodedata,
            "np": np, "preprocess_arabic_text": cls.preprocess,
            "time": SimpleNamespace(perf_counter=lambda: 0.0), "uuid4": lambda: "fixed-message-id",
            "ASR_GPU_AVAILABLE": False, "deployment_gpu_model": None,
        }
        config_names = {
            "ASR_SAMPLE_RATE", "ASR_LANGUAGE", "SUPPORTED_AUDIO_FORMATS", "INPUT_AGENT_CONFIG",
            "DEPLOYMENT_ASR_CONFIG",
        }
        config = ast.parse("".join(cells["020bb03e"]["source"]))
        for node in config.body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in config_names:
                    namespace[name] = ast.literal_eval(node.value)

        for cell_id in (
            "5b954820", "f99bb1a5", "731e5541", "fa286d8a", "ab8c7fb3", "b20757a6", "d41db457",
            "582b00cc", "a1bf5209", "294cca73", "eeeabfa0", "5f20ac14", "eb7baef4", "5e30a67b",
            "a5a6cefa", "b1914d8d", "b4fccad7",
        ):
            tree = ast.parse("".join(cells[cell_id]["source"]))
            definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
            exec(compile(ast.Module(body=definitions, type_ignores=[]), f"original:{cell_id}", "exec"), namespace)
            if cell_id == "ab8c7fb3":
                namespace["legacy_classifier"] = namespace["recognize_input_type"]
        cls.old = namespace

    def setUp(self):
        self.cpu = fake_model("cpu", "int8")
        self.old["asr_model"] = self.cpu
        self.old["ASR_GPU_AVAILABLE"] = False
        self.pipeline = speech.SpeechPipeline(
            self.preprocess, get_cpu_model=lambda: self.cpu,
            sample_rate=self.old["ASR_SAMPLE_RATE"], language=self.old["ASR_LANGUAGE"],
            audio_formats=self.old["SUPPORTED_AUDIO_FORMATS"], input_config=self.old["INPUT_AGENT_CONFIG"],
        )
        self.enterContext(patch.object(speech, "time", self.old["time"]))
        self.enterContext(patch.object(speech, "uuid4", self.old["uuid4"]))
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.audio = Path(folder) / "synth.wav"
        self.audio.write_bytes(b"synthetic")
        self.waveform = np.full(8000, 0.1, dtype=np.float32)

    def test_classifier_and_normalization_match_legacy_functions(self):
        for value in (self.audio, "file.PDF", Path("file.PDF"), 0, None, "  ", CLAIM):
            self.assertEqual(speech.recognize_input_type(value), self.old["recognize_input_type"](value))
            self.assertEqual(speech.recognize_input_type(value, legacy_path_handling=True),
                             self.old["legacy_classifier"](value))
        texts = (None, "", f"\u200f{CLAIM}\u060cFoo-BAR 20%", "\ufefb\u0640   ABC", CORRECTION)
        for text in texts:
            self.assertEqual(self.pipeline.normalize_asr_evaluation(text), self.old["normalize_asr_evaluation"](text))
            self.assertEqual(self.pipeline.recovery_normalize_words(text), self.old["recovery_normalize_words"](text))
            for prediction in texts:
                self.assertEqual(self.pipeline.calculate_recovery_wer(text, prediction),
                                 self.old["calculate_recovery_wer"](text, prediction))
                self.assertEqual(speech.edit_distance(text or "", prediction or ""),
                                 self.old["edit_distance"](text or "", prediction or ""))

    def test_complete_results_match_across_agent_versions(self):
        for name in ("run_input_agent", "run_input_agent_v2", "run_input_agent_v3"):
            for value in (CLAIM, "", Path("unsupported.txt"), self.audio):
                for replies in ([transcript()], [transcript(-2), transcript()], [transcript(-2), transcript(-3)],
                                [RuntimeError(), RuntimeError()]):
                    with self.subTest(name=name, value=value, replies=replies):
                        old_decoder, new_decoder = Mock(return_value=self.waveform), Mock(return_value=self.waveform)
                        old_asr, new_asr = fake_transcriber(side_effect=replies), fake_transcriber(side_effect=replies)
                        expected = self.old[name](value, decoder=old_decoder, transcriber=old_asr)
                        actual = getattr(self.pipeline, name)(value, decoder=new_decoder, transcriber=new_asr)
                        self.assertEqual(actual, expected)
                        self.assertEqual(new_decoder.call_args_list, old_decoder.call_args_list)
                        self.assertEqual(new_asr.call_args_list, old_asr.call_args_list)
                        if actual["status"] in {"NEEDS_CONFIRMATION", "NEEDS_REVIEW"}:
                            for text in (None, "invalid", CLAIM, CORRECTION):
                                self.assertEqual(self.pipeline.confirm_audio_claim(actual, text),
                                                 self.old["confirm_audio_claim"](expected, text))

    def test_cpu_and_gpu_fallback_match_legacy_traces_and_state(self):
        expected = self.old["agent_transcribe_attempt"](self.waveform, 10, True)
        original_call = self.cpu.transcribe.call_args
        self.assertEqual(self.pipeline.agent_transcribe_attempt(self.waveform, 10, True), expected)
        self.assertEqual(self.cpu.transcribe.call_args, original_call)
        for enabled, forced in ((True, False), (False, False), (True, True)):
            self.old["ASR_GPU_AVAILABLE"] = self.pipeline.gpu_available = enabled
            gpu = fake_model("cuda", "float16")
            gpu.transcribe.side_effect = RuntimeError("synthetic GPU failure")
            old_loader, new_loader = Mock(return_value=gpu), Mock(return_value=gpu)
            old_transcriber = self.old["make_deployment_transcriber"](forced, old_loader)
            new_transcriber = self.pipeline.make_deployment_transcriber(forced, new_loader)
            for beam, vad in ((5, False), (10, True)):
                self.assertEqual(new_transcriber(self.waveform, beam, vad), old_transcriber(self.waveform, beam, vad))
            self.assertEqual(new_transcriber.backend_state, old_transcriber.backend_state)
            self.assertEqual(new_loader.call_args_list, old_loader.call_args_list)

    def test_baseline_transcription_matches_legacy_call_and_return_values(self):
        with (
            patch.dict(self.old, {"decode_arabic_audio": Mock(return_value=self.waveform)}),
            patch.object(self.pipeline, "decode_arabic_audio", return_value=self.waveform),
        ):
            expected = self.old["transcribe_arabic_audio"](self.audio)
            original_call = self.cpu.transcribe.call_args
            actual = self.pipeline.transcribe_arabic_audio(self.audio)
        self.assertEqual(actual, expected)
        self.assertEqual(self.cpu.transcribe.call_args, original_call)

    def test_notebook_wrappers_keep_signatures_and_default_handoff(self):
        ids = ("5b954820", "f99bb1a5", "731e5541", "fa286d8a", "ab8c7fb3", "b20757a6", "d41db457",
               "582b00cc", "a1bf5209", "294cca73", "eeeabfa0", "5f20ac14", "eb7baef4", "5e30a67b",
               "a5a6cefa", "b1914d8d", "b4fccad7")
        snapshots = [
            {cell["id"]: cell for cell in json.loads(path.read_bytes())["cells"]}
            for path in (Path(BASELINE), NOTEBOOK)
        ]
        runtime = load_notebook(*CORE_CELLS, "mig-speech-pipeline", "e273566c", "a952f79c")
        runtime.asr_model = self.cpu
        runtime.time, runtime.uuid4 = self.old["time"], self.old["uuid4"]
        namespace = vars(runtime)
        for cell_id in ids:
            old, new = (ast.parse("".join(cells[cell_id]["source"])) for cells in snapshots)
            old_defs = {n.name: ast.dump(n.args) for n in old.body if isinstance(n, ast.FunctionDef)}
            new_defs = {n.name: ast.dump(n.args) for n in new.body if isinstance(n, ast.FunctionDef)}
            self.assertEqual(new_defs, old_defs, cell_id)
            if cell_id == "5b954820":
                setup = next(n.value for n in new.body if isinstance(n, ast.Assign)
                             and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "_speech_pipeline")
                self.assertEqual(ast.unparse(setup.func), "SpeechPipeline")
                namespace["_speech_pipeline"] = eval(compile(ast.Expression(setup), "<synthetic config>", "eval"),
                                                     namespace)
            definitions = [n for n in new.body if isinstance(n, ast.FunctionDef)]
            exec(compile(ast.Module(body=definitions, type_ignores=[]), f"wrapper:{cell_id}", "exec"), namespace)
            if cell_id == "a1bf5209":
                self.assertEqual(namespace["run_input_agent"](Path("a.pdf"))["input_type"], "AUDIO")
            elif cell_id == "294cca73":
                self.assertEqual(namespace["run_input_agent"](Path("a.pdf"))["input_type"], "UNSUPPORTED_FILE")

        with patch.object(namespace["_speech_pipeline"], "decode_arabic_audio", return_value=self.waveform):
            candidate = namespace["run_input_agent_v3"](self.audio, force_cpu=True)
        expected = self.old["run_input_agent_v3"](self.audio, force_cpu=True, decoder=lambda _: self.waveform)
        self.assertEqual(candidate, expected)
        self.assertEqual(namespace["confirm_audio_claim"](candidate, CLAIM),
                         self.old["confirm_audio_claim"](expected, CLAIM))
