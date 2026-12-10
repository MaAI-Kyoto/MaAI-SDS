"""VOICEVOX Core は、Python パッケージだけでなくランタイム（ORT・辞書・音声モデル）もそろって初めて
「インストール済み」になる。

Docker のイメージはパッケージを最初から含むので、以前はランタイムが無くても入っていると見なされ、
エンジン管理が VoicevoxRuntime を走らせなかった。また、相対パスをデータの置き場（/host_repo）で
解決すると、ホストの Windows 用ランタイムの辞書と音声モデルで「そろっている」と見なしてしまう。
MAAI_SDS_VOICEVOX_RUNTIME（VoicevoxRuntime が置き、TTS が最初に見る場所）があればそこだけを見る。
"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from maai_sds import engine_manager as em

_RUNTIME_FILES = ("dict/open_jtalk_dic_utf_8-1.11/sys.dic", "models/vvms/0.vvm")


def _ort_rel() -> str:
    """この OS で確かめる ORT（voicevox_runtime/ から下）。"""
    return em._posixify_probe_path(em._VOICEVOX_ORT_PROBE)[len("voicevox_runtime/"):]


def _fill(runtime: Path, *, ort: bool = True) -> None:
    rels = list(_RUNTIME_FILES) + ([_ort_rel()] if ort else [])
    for rel in rels:
        (runtime / rel).parent.mkdir(parents=True, exist_ok=True)
        (runtime / rel).write_bytes(b"x")


def _voicevox(module_present: bool = True) -> em.EngineInfo:
    with mock.patch.object(em, "_module_is_present", return_value=module_present):
        return next(e for e in em.list_engines() if e.id == "tts-voicevox")


class VoicevoxProbeTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.runtime = self.root / "voicevox_runtime_linux"
        self.runtime.mkdir()
        env = mock.patch.dict(os.environ, {"MAAI_SDS_VOICEVOX_RUNTIME": str(self.runtime)})
        env.start()
        self.addCleanup(env.stop)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_package_without_runtime_is_not_installed(self) -> None:
        info = _voicevox()
        self.assertFalse(info.installed)
        self.assertIn("VoicevoxRuntime", info.setup_steps)
        plan = em.plan_engine_changes([info], {"tts-voicevox"})
        self.assertIn("tts-voicevox", plan["install"])

    def test_package_with_runtime_is_installed(self) -> None:
        _fill(self.runtime)
        self.assertTrue(_voicevox().installed)

    def test_runtime_without_package_is_not_installed(self) -> None:
        _fill(self.runtime)
        self.assertFalse(_voicevox(module_present=False).installed)

    def test_dictionary_and_model_without_ort_is_not_installed(self) -> None:
        _fill(self.runtime, ort=False)
        self.assertFalse(_voicevox().installed)

    def test_env_runtime_is_the_only_place_checked(self) -> None:
        # データの置き場（Docker の /host_repo）に Windows 用のランタイムがあっても見ない
        resolved = em._resolve_probe_path("voicevox_runtime/models/vvms/0.vvm")
        self.assertEqual(resolved, self.runtime / "models" / "vvms" / "0.vvm")
        host_repo = self.root / "host_repo"
        _fill(host_repo / "voicevox_runtime")
        with mock.patch.object(em._paths, "resolve_under_repo", side_effect=lambda p: host_repo / p):
            self.assertFalse(_voicevox().installed)
        _fill(self.runtime)
        with mock.patch.object(em._paths, "resolve_under_repo", side_effect=lambda p: host_repo / p):
            self.assertTrue(_voicevox().installed)

    def test_without_env_paths_resolve_under_the_repository(self) -> None:
        with mock.patch.dict(os.environ, {"MAAI_SDS_VOICEVOX_RUNTIME": ""}), \
                mock.patch.object(em._paths, "resolve_under_repo", side_effect=lambda p: self.root / p):
            self.assertEqual(
                em._resolve_probe_path("voicevox_runtime/models/vvms/0.vvm"),
                self.root / "voicevox_runtime/models/vvms/0.vvm",
            )

    def test_ort_name_follows_the_os(self) -> None:
        with mock.patch.object(em.os, "name", "posix"):
            with mock.patch.object(em.sys, "platform", "linux"):
                linux = em._posixify_probe_path(em._VOICEVOX_ORT_PROBE)
            with mock.patch.object(em.sys, "platform", "darwin"):
                mac = em._posixify_probe_path(em._VOICEVOX_ORT_PROBE)
        self.assertEqual(linux, "voicevox_runtime/onnxruntime/lib/libvoicevox_onnxruntime.so")
        self.assertEqual(mac, "voicevox_runtime/onnxruntime/lib/libvoicevox_onnxruntime.dylib")


if __name__ == "__main__":
    unittest.main()
