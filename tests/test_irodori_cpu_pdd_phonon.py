"""Irodori の PDD（speech.cpp）・irodori-cpu・Phonon と、既定の ASR（Kanaria）のつながり。"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from maai_sds import engine_manager, irodori_cpu, speechcpp
from maai_sds.dialog import settings as vds
from maai_sds.tts import engines, engines_phonon
from maai_sds.tts.playback_service import is_binary_stream_engine, is_worker_engine
from maai_sds.tts.worker import ENGINE_FACTORIES, TEXT_STREAM_ENGINES

_REPO = Path(__file__).resolve().parents[1]
_PDD = speechcpp.IRODORI_V5_PDD4


class _FakeWorker:
    sample_rate = 48000

    def __init__(self, model, **kw):
        self.model, self.kw, self.voices, self.requests = model, kw, [], []

    def start(self):
        return self

    def add_voice(self, name, path):
        self.voices.append((name, path))

    def synthesize(self, text, *, on_chunk=None, **options):
        self.requests.append(options)
        audio = np.ones(4800, dtype=np.int16)
        if on_chunk is not None:
            on_chunk(audio)
        return audio, self.sample_rate

    def close(self):
        pass


class PddTest(unittest.TestCase):
    def _run(self, cfg):
        with mock.patch.object(speechcpp, "SpeechCppWorker", _FakeWorker):
            engine = engines.make_irodori_engine(vds.build_tts_worker_config(cfg, "Irodori-v4"))
            engine.load()
            engine.synthesize({"text": "はい", "voice": cfg.get("tts_voice_irodori", "")})
            engine.synthesize_stream({"text": "はい", "voice": cfg.get("tts_voice_irodori", "")}, lambda _b: None)
            return engine._worker

    def test_pdd_gets_the_light_decoder_and_no_steps(self) -> None:
        """PDD は steps を渡すと起動に失敗する（unsupported）。"""
        worker = self._run({"irodori_speechcpp_model": _PDD, "irodori_speechcpp_steps": "6"})
        self.assertEqual(worker.kw["options"], {})
        self.assertEqual([name for name, _ in worker.voices], ["ref"])
        for request in worker.requests:
            self.assertEqual(request["codec_decoder"], "w768-48k")
            self.assertEqual(request["voice"], "ref")

    def test_pdd_takes_the_description_as_the_voice(self) -> None:
        worker = self._run({"irodori_speechcpp_model": _PDD, "tts_voice_irodori": "低い声の男性"})
        self.assertEqual(worker.requests[0]["voice_caption"], "低い声の男性")
        self.assertNotIn("instructions", worker.requests[0])

    def test_mf_is_unchanged(self) -> None:
        worker = self._run({"irodori_speechcpp_model": "irodori-tts-v5-mf:q8_0", "tts_voice_irodori": "低い声の男性"})
        self.assertEqual(worker.kw["options"], {"steps": 4})
        self.assertEqual(worker.requests[0]["instructions"], "低い声の男性")
        self.assertNotIn("codec_decoder", worker.requests[0])


class IrodoriCpuTest(unittest.TestCase):
    def test_engine_makes_a_voice_file_once_and_passes_it_on_the_command_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe, wav = root / "irodori-cpu.exe", root / "声.wav"
            exe.write_bytes(b"")
            wav.write_bytes(b"RIFF")
            runs = []

            def fake_run(args, **_kw):
                runs.append(args)
                Path(args[-1]).write_bytes(b"voice")
                return subprocess.CompletedProcess(args, 0, "", "")

            cfg = vds.build_tts_worker_config(
                {"irodori_backend": "irodori-cpu", "irodori_cpu_threads": "6", "irodori_cpu_exe": str(exe),
                 "irodori_reference_audio": str(wav)}, "Irodori-v4")
            with mock.patch.dict(speechcpp.os.environ, {"MAAI_SDS_SPEECHCPP_MODELS": tmp}), \
                    mock.patch.object(irodori_cpu.subprocess, "run", side_effect=fake_run), \
                    mock.patch.object(irodori_cpu.IrodoriCpuWorker, "start", lambda self: self):
                commands = []
                for _ in range(2):
                    engine = engines.make_irodori_engine(cfg)
                    self.assertIsInstance(engine, engines.IrodoriCpuEngine)
                    engine.load()
                    commands.append(engine._worker._command())
            self.assertEqual(len(runs), 1)  # 2 回目は作ってある声のファイルを使う
            command = commands[0]
            self.assertEqual(command[:3], [str(exe), "worker", "irodori-tts-v5-mf:q8_0"])
            self.assertEqual(command[command.index("--threads") + 1], "6")
            name, _, path = command[command.index("--add-voice") + 1].partition("=")
            self.assertEqual(name, "ref")
            self.assertTrue(path.endswith(".voice.gguf"))
            self.assertNotIn("--device", command)
            self.assertNotIn("--steps", command)

    def test_failed_voice_leaves_no_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(speechcpp.os.environ, {"MAAI_SDS_SPEECHCPP_MODELS": tmp}), \
                mock.patch.object(irodori_cpu.subprocess, "run",
                                  return_value=subprocess.CompletedProcess([], 1, "", "broken wav")):
            wav = Path(tmp) / "a.wav"
            wav.write_bytes(b"x")
            with self.assertRaisesRegex(RuntimeError, "broken wav"):
                irodori_cpu.make_voice_file(Path("exe"), wav)
            self.assertEqual(list(Path(tmp).rglob("*.gguf")), [])

    def test_versions_agree_with_the_setup_scripts(self) -> None:
        ps = (_REPO / "scripts/setup_assets.ps1").read_text(encoding="utf-8-sig")
        sh = (_REPO / "scripts/setup_assets.sh").read_text(encoding="utf-8")
        build = (_REPO / "scripts/irodori_cpu/build_windows.ps1").read_text(encoding="utf-8-sig")
        self.assertIn(f'$IrodoriCpuVersion = "{irodori_cpu.VERSION}"', ps)
        self.assertIn(f'IRODORI_CPU_VERSION="{irodori_cpu.VERSION}"', sh)
        name = re.search(r'\$IrodoriCpuBuild = "([^"]+)"', ps).group(1)
        self.assertIn(f'$name = "{name}-windows-x64"', build)
        self.assertEqual(re.search(r'\$commit = "([0-9a-f]{40})"', build).group(1),
                         re.search(r'IRODORI_CPU_COMMIT="([0-9a-f]{40})"', sh).group(1))


class PhononTest(unittest.TestCase):
    def test_registered_as_a_streaming_worker_engine(self) -> None:
        self.assertIn("Phonon-40M", ENGINE_FACTORIES)
        self.assertIn("Phonon-40M", TEXT_STREAM_ENGINES)
        self.assertTrue(is_worker_engine("Phonon-40M") and is_binary_stream_engine("Phonon-40M"))
        self.assertIn("Phonon-40M", vds._WEB_WORKER_TTS)
        self.assertEqual(vds.build_tts_inputs({}, engine="Phonon-40M", utterance="はい")["port"], 0)

    def test_missing_model_points_to_the_engine_manager(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(engine_manager, "require_module_installed"):
            engine = engines_phonon.PhononEngine({"model_dir": tmp, "threads": 4})
            with self.assertRaisesRegex(RuntimeError, "エンジン管理"):
                engine.load()

    def test_chunks_become_16k_pcm(self) -> None:
        class _Stream(list):
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return None

        engine = engines_phonon.PhononEngine({})
        engine._tts = mock.Mock(sample_rate=24000)
        engine._tts.stream.return_value = _Stream([np.full(2400, 0.5, np.float32), np.full(2400, 2.0, np.float32)])
        parts: list[bytes] = []
        total, _ = engine.synthesize_stream({"text": "はい"}, parts.append)
        pcm = np.frombuffer(b"".join(parts), dtype=">i2")
        self.assertEqual(total, pcm.size * 2)
        self.assertAlmostEqual(pcm.size, 3200, delta=2)
        self.assertEqual((int(pcm[100]), int(pcm[-100])), (16384, 32767))  # 1.0 を超える値は頭打ちにする

    def test_gated_model_explains_what_to_do(self) -> None:
        from huggingface_hub.errors import GatedRepoError

        error = GatedRepoError("gated", response=mock.Mock(status_code=403, headers={}))
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("huggingface_hub.hf_hub_download", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "利用条件に同意"):
                engines_phonon.download_model(Path(tmp), log=lambda _m: None)


class DefaultsAndSetupTest(unittest.TestCase):
    def test_kanaria_is_the_default_asr(self) -> None:
        self.assertEqual(vds.build_asr_config_dict({})["asr_engine"], "kanaria-onnx")
        for name in ("controller_config.example.json", "controller_config.docker.example.json"):
            cfg = json.loads((_REPO / name).read_text(encoding="utf-8"))
            self.assertEqual(cfg["asr_engine"], "kanaria-onnx")
        ps = (_REPO / "scripts/setup_assets.ps1").read_text(encoding="utf-8-sig")
        sh = (_REPO / "scripts/setup_assets.sh").read_text(encoding="utf-8")
        self.assertIn("if (-not $SkipSherpaModels)   { Invoke-KanariaModel }", ps)
        self.assertIn("default_steps=(KanariaModel ", sh)

    def test_every_setup_step_exists_in_both_scripts(self) -> None:
        ps = (_REPO / "scripts/setup_assets.ps1").read_text(encoding="utf-8-sig")
        sh = (_REPO / "scripts/setup_assets.sh").read_text(encoding="utf-8")
        for info in engine_manager._ENGINE_DEFINITIONS:
            for step in info.setup_steps:
                self.assertRegex(ps, rf'"{step}"\s*\{{', f"{info.id}: {step}")
                self.assertRegex(sh, rf"(?m)^\s+{step}\)", f"{info.id}: {step}")

    def test_reazonspeech_is_not_reported_installed_without_its_model(self) -> None:
        """既定で取らなくなったので、sherpa-onnx の本体だけで「導入済み」と出してはいけない。"""
        info = next(e for e in engine_manager._ENGINE_DEFINITIONS if e.id == "asr-sherpa")
        self.assertTrue(info.probe_paths)


if __name__ == "__main__":
    unittest.main()
