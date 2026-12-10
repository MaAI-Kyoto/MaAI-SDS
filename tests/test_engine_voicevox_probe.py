"""VOICEVOX Core は、Python パッケージだけでなくランタイム（辞書と音声モデル）もそろって初めて
「インストール済み」になる。Docker のイメージはパッケージを最初から含むので、以前はランタイムが
無くても入っていると見なされ、エンジン管理が VoicevoxRuntime を走らせなかった。
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from maai_sds import engine_manager as em


class VoicevoxProbeTest(unittest.TestCase):
    def _voicevox(self, root: Path) -> em.EngineInfo:
        with mock.patch.object(em, "_resolve_probe_path", side_effect=lambda p: root / p), \
                mock.patch.object(em, "_module_is_present", return_value=True):
            return next(e for e in em.list_engines() if e.id == "tts-voicevox")

    def test_package_without_runtime_is_not_installed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            info = self._voicevox(Path(tmp))
        self.assertFalse(info.installed)
        self.assertIn("VoicevoxRuntime", info.setup_steps)

    def test_package_with_runtime_is_installed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel in ("voicevox_runtime/dict/open_jtalk_dic_utf_8-1.11/sys.dic",
                        "voicevox_runtime/models/vvms/0.vvm"):
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_bytes(b"x")
            info = self._voicevox(root)
        self.assertTrue(info.installed)

    def test_runtime_without_package_is_not_installed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel in ("voicevox_runtime/dict/open_jtalk_dic_utf_8-1.11/sys.dic",
                        "voicevox_runtime/models/vvms/0.vvm"):
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_bytes(b"x")
            with mock.patch.object(em, "_resolve_probe_path", side_effect=lambda p: root / p), \
                    mock.patch.object(em, "_module_is_present", return_value=False):
                info = next(e for e in em.list_engines() if e.id == "tts-voicevox")
        self.assertFalse(info.installed)

    def test_plan_installs_voicevox_when_runtime_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            info = self._voicevox(Path(tmp))
        plan = em.plan_engine_changes([info], {"tts-voicevox"})
        self.assertIn("tts-voicevox", plan["install"])


if __name__ == "__main__":
    unittest.main()
