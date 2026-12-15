"""Kanaria v1.0（kanaria-onnx）：設定から sherpa-onnx の読み込みまでがつながっていること。"""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from maai_sds import engine_manager
from maai_sds.asr.engines_sherpa_offline import AsrSherpaOfflineEnginesMixin
from maai_sds.asr.ort_windows_preload import _SHERPA_ASR_ENGINES
from maai_sds.asr.service import SHERPA_DECODE_ENGINES
from maai_sds.dialog.settings import build_asr_config_dict

_REPO = Path(__file__).resolve().parents[1]
_DIR = "sherpa-onnx-kanaria-v1.0"


class _Engine(AsrSherpaOfflineEnginesMixin):
    def __init__(self, root: Path, provider: str) -> None:
        self.kanaria_onnx_model_dir = str(root)
        self.kanaria_onnx_provider = provider
        self.kanaria_onnx_num_threads = 4
        self.calls: list[dict] = []

    def _import_sherpa_onnx(self):
        def from_transducer(**kw):
            self.calls.append(kw)
            return object()
        return SimpleNamespace(OfflineRecognizer=SimpleNamespace(from_transducer=from_transducer))

    def _resolve_model_path(self, raw: str) -> str:
        return raw

    def _sherpa_onnx_version_str(self) -> str:
        return "test"

    def _log(self, _msg: str) -> None:
        pass


class KanariaEngineTest(unittest.TestCase):
    def _load(self, provider: str, names: tuple[str, ...]) -> _Engine:
        with tempfile.TemporaryDirectory() as tmp:
            for n in names:
                (Path(tmp) / n).write_bytes(b"")
            e = _Engine(Path(tmp), provider)
            e._init_engine_kanaria_onnx()
            return e

    def test_cpu_uses_q8_and_gpu_prefers_fp32(self) -> None:
        common = ("decoder.onnx", "joiner.onnx", "tokens.txt")
        both = common + ("encoder.q8.onnx", "encoder.onnx")
        for provider, names, want in (("cpu", both, "encoder.q8.onnx"), ("cuda", both, "encoder.onnx"),
                                      ("cuda", common + ("encoder.q8.onnx",), "encoder.q8.onnx")):
            e = self._load(provider, names)
            self.assertEqual(Path(e.calls[0]["encoder"]).name, want)
            self.assertEqual(e.calls[0]["provider"], provider)
            # 無音が無いと文頭の「人気（ひとけ）」などを聞き誤る
            self.assertTrue(e._sherpa_needs_lead_silence)
            self.assertEqual(e._sherpa_lead_silence_sec, 0.32)

    def test_missing_files_are_named(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "encoder, joiner"):
            self._load("cpu", ("decoder.onnx", "tokens.txt"))

    def test_engine_is_registered_everywhere(self) -> None:
        self.assertIn("kanaria-onnx", SHERPA_DECODE_ENGINES)
        self.assertIn("kanaria-onnx", _SHERPA_ASR_ENGINES)

    def test_settings_reach_the_worker_config(self) -> None:
        cfg = build_asr_config_dict({"asr_engine": "kanaria-onnx", "asr_kanaria_onnx_num_threads": "6"})
        self.assertEqual(cfg["asr_engine"], "kanaria-onnx")
        self.assertEqual(cfg["kanaria_onnx_model_dir"], _DIR)
        self.assertEqual(cfg["kanaria_onnx_num_threads"], 6)
        self.assertEqual(cfg["kanaria_onnx_provider"], "cpu")

    def test_both_setup_scripts_fetch_the_same_pinned_files(self) -> None:
        info = next(e for e in engine_manager._ENGINE_DEFINITIONS if e.id == "asr-kanaria")
        self.assertEqual(info.setup_steps, ("KanariaModel",))
        ps = (_REPO / "scripts/setup_assets.ps1").read_text(encoding="utf-8")
        sh = (_REPO / "scripts/setup_assets.sh").read_text(encoding="utf-8")
        want = dict(re.findall(r'^\s+"([\w.]+)" = "([0-9a-f]{64})"$', ps, re.M))
        got = dict(re.findall(r"^([\w.]+) ([0-9a-f]{64})$", sh, re.M))
        self.assertEqual(want, got)
        self.assertEqual({f"{_DIR}/{n}" for n in want}, set(info.probe_paths))
        rev = r"Parakeet-Inc/kanaria/resolve/([0-9a-f]{40})/"
        self.assertEqual(re.findall(rev, ps), re.findall(rev, sh))


if __name__ == "__main__":
    unittest.main()
