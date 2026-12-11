"""「音声対話を開始していないときは相槌・頷きを出さない」（設定 `maai_react_only_in_dialog`）。"""

from __future__ import annotations

import os
import unittest

from maai_sds.dialog import settings as vds
from maai_sds.dialog.orchestrator import DialogOrchestrator

_NOD = {"nod_repetitions": [0.6, 0.3, 0.1], "nod_swing_up": 0.2, "nod_range": 0.1, "nod_speed": 0.2}
_CFG = {
    "maai_backchannel_enabled": True, "maai_backchannel_prob_threshold": 0.4,
    "maai_backchannel_consecutive_frames": 1, "maai_backchannel_min_interval_sec": 0,
    "nod_para_enabled": True, "nod_para_prob_threshold": 0.4,
    "nod_para_min_consecutive_frames": 1, "nod_para_min_interval_ms": 0,
}


class ReactOnlyInDialogTest(unittest.TestCase):
    def _run(self, **cfg) -> tuple[DialogOrchestrator, dict[str, object], list, list]:
        nods: list = []
        bcs: list = []
        orch = DialogOrchestrator(
            on_nod_motion=nods.append, on_request_nonstream_tts=lambda text, src: bcs.append(text))
        settings = vds.build_dialog_orchestrator_settings({**_CFG, **cfg})
        orch.update_settings(settings)  # MaAI だけを起動したときも、設定はこの形で届く
        return orch, settings, nods, bcs

    @staticmethod
    def _react(orch: DialogOrchestrator) -> None:
        for p in (0.1, 0.9):
            orch.on_maai_nod_result({**_NOD, "p_nod": p})
            orch.on_maai_bc_result({"p_bc": p})

    def test_off_by_default_so_maai_alone_still_reacts(self) -> None:
        orch, settings, nods, bcs = self._run()
        self.assertFalse(settings["maai_react_only_in_dialog"])
        self._react(orch)
        self.assertEqual((len(nods), len(bcs)), (1, 1))

    def test_on_reacts_only_between_start_and_stop(self) -> None:
        orch, settings, nods, bcs = self._run(maai_react_only_in_dialog=True)
        self._react(orch)
        self.assertEqual((len(nods), len(bcs)), (0, 0))
        orch.start(settings)
        self._react(orch)
        self.assertEqual((len(nods), len(bcs)), (1, 1))
        orch.stop()
        self._react(orch)
        self.assertEqual((len(nods), len(bcs)), (1, 1))

    def test_switching_it_off_takes_effect_without_a_restart(self) -> None:
        orch, _, nods, bcs = self._run(maai_react_only_in_dialog=True)
        self._react(orch)
        orch.update_settings(vds.build_dialog_orchestrator_settings({**_CFG, "maai_react_only_in_dialog": False}))
        self._react(orch)
        self.assertEqual((len(nods), len(bcs)), (1, 1))


class CheckboxTest(unittest.TestCase):
    def test_checkbox_is_loaded_and_saved(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        try:
            from PySide6.QtWidgets import QCheckBox
        except ImportError:
            self.skipTest("PySide6 is not installed")
        from types import SimpleNamespace

        from PySide6.QtWidgets import QApplication

        from maai_sds.gui.controller import MMDAgentController

        self.app = QApplication.instance() or QApplication([])
        fake = SimpleNamespace(maai_react_only_in_dialog_check=QCheckBox())
        key = "maai_react_only_in_dialog"
        for cfg, want in (({}, False), ({key: True}, True), ({key: False}, False)):
            MMDAgentController._apply_app_config_field(fake, cfg, key)
            self.assertEqual(MMDAgentController._read_app_config_field(fake, key), want)


if __name__ == "__main__":
    unittest.main()
