"""エンジン管理の「稼働中」チェックと、macOS の audio.cpp サーバーの選び方。

- Web 版は、画面のパネルで起動・停止するモジュール（asr・llm・tts・maai）だけを数える。
  audio_output は自動で起動して画面からは止められないので、数えると起動直後から
  「稼働中: audio_output」の 409 でエンジン管理が使えなかった（Qt 版はもともと数えない）。
- macOS では、設定に書かれた Windows の .exe が実在しても候補にしない。
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from maai_sds import paths
from maai_sds.config_store import ConfigStore
from maai_sds.web.server import OrchestratorBridge


class WebEngineManagerBusyTest(unittest.TestCase):
    def _bridge(self) -> OrchestratorBridge:
        return OrchestratorBridge(ConfigStore(Path(tempfile.gettempdir()) / "unused_busy.json"))

    def test_audio_output_alone_does_not_block(self) -> None:
        bridge = self._bridge()
        bridge.module_states.update(audio_output="running", asr="stopped", tts="stopped")
        self.assertEqual(bridge.running_modules(), [])

    def test_panel_modules_block(self) -> None:
        bridge = self._bridge()
        bridge.module_states.update(audio_output="running", tts="starting", maai="running", llm="error")
        self.assertEqual(bridge.running_modules(), ["maai", "tts"])

    def test_same_modules_as_qt(self) -> None:
        from maai_sds.gui.controller import MMDAgentController

        self.assertEqual(set(OrchestratorBridge._PANEL_MODULES), set(MMDAgentController._MODULE_PANEL_KEYS))


class MacosAudiocppServerTest(unittest.TestCase):
    def test_existing_windows_exe_is_not_used_on_macos(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "audiocpp_server.exe"
            exe.write_bytes(b"MZ")
            with mock.patch.object(sys, "platform", "darwin"):
                self.assertNotEqual(paths.resolve_audiocpp_server(str(exe)), exe)
            with mock.patch.object(sys, "platform", "win32"):
                self.assertEqual(paths.resolve_audiocpp_server(str(exe)), exe)

    def test_configured_macos_binary_is_still_used(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server = Path(tmp) / "audiocpp_server"
            server.write_bytes(b"\xcf\xfa\xed\xfe")
            with mock.patch.object(sys, "platform", "darwin"):
                self.assertEqual(paths.resolve_audiocpp_server(str(server)), server)


if __name__ == "__main__":
    unittest.main()
