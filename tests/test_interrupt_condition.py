"""割り込む条件（voice_dialog_interrupt_condition：p_now / p_now_and_future）。"""

from __future__ import annotations

import unittest

from maai_sds.dialog import settings as vds
from maai_sds.dialog.orchestrator import DialogOrchestrator


def _interrupted(events: list[dict]) -> bool:
    return any(str(ev.get("type")) == "request_interrupt" for ev in events)


class InterruptConditionTest(unittest.TestCase):
    def _orch(self, condition: str | None) -> DialogOrchestrator:
        orch = DialogOrchestrator()
        settings: dict[str, object] = {
            "interrupt_on_user_speech": True,
            "interrupt_vad_threshold": 0.5,
            "interrupt_p_now_threshold": 0.5,
        }
        if condition is not None:
            settings["interrupt_condition"] = condition
        orch.start(settings)
        orch.state.opening_tts_pending = False
        return orch

    def _frame(self, orch: DialogOrchestrator, vad: float, p_now: float, p_future: float | None) -> bool:
        result: dict[str, object] = {"silero_vad_score": vad, "p_now": [1.0 - p_now, p_now]}
        if p_future is not None:
            result["p_future"] = [1.0 - p_future, p_future]
        return _interrupted(orch.on_maai_result(result))

    def test_default_is_p_now_and_ignores_p_future(self) -> None:
        orch = self._orch(None)
        self.assertTrue(self._frame(orch, 0.9, 0.2, 0.8))

    def test_and_mode_needs_p_future_below_the_threshold(self) -> None:
        orch = self._orch("p_now_and_future")
        self.assertFalse(self._frame(orch, 0.9, 0.2, 0.8))
        self.assertTrue(self._frame(orch, 0.9, 0.2, 0.3))

    def test_and_mode_still_needs_vad_and_p_now(self) -> None:
        orch = self._orch("p_now_and_future")
        self.assertFalse(self._frame(orch, 0.1, 0.2, 0.3))
        self.assertFalse(self._frame(orch, 0.9, 0.7, 0.3))

    def test_and_mode_falls_back_to_p_now_without_p_future(self) -> None:
        orch = self._orch("p_now_and_future")
        self.assertTrue(self._frame(orch, 0.9, 0.2, None))

    def test_setting_reaches_the_orchestrator(self) -> None:
        build = vds.build_dialog_orchestrator_settings
        self.assertEqual(build({})["interrupt_condition"], "p_now")
        self.assertEqual(
            build({"voice_dialog_interrupt_condition": "p_now_and_future"})["interrupt_condition"], "p_now_and_future"
        )
        self.assertEqual(build({"voice_dialog_interrupt_condition": "nonsense"})["interrupt_condition"], "p_now")
        self.assertEqual(
            build({"voice_dialog_interrupt_condition": "user_p_bins"})["interrupt_condition"], "user_p_bins"
        )
        self.assertEqual(build({})["interrupt_p_bins_threshold"], 0.5)
        self.assertEqual(build({"voice_dialog_interrupt_p_bins_threshold": "0.35"})["interrupt_p_bins_threshold"], 0.35)

    def _bins_frame(self, orch: DialogOrchestrator, vad: float, user_future: float, p_now: float = 0.6) -> bool:
        # p_now / p_future はシステムが話している間のようにシステム側（0.6）へ寄せておく
        result: dict[str, object] = {
            "silero_vad_score": vad, "p_now": [1.0 - p_now, p_now], "p_future": [0.3, 0.7],
            "p_bins_now": [0.9, 0.9], "p_bins_future": [user_future, 0.8],
        }
        return _interrupted(orch.on_maai_result(result))

    def test_user_p_bins_interrupts_when_the_user_keeps_talking(self) -> None:
        """p_now / p_future がシステム側に寄っていても、ユーザーがこの先も話していそうなら止める。"""
        orch = self._orch("user_p_bins")
        # 1 フレームだけでは止めない（物音など）。2 フレーム続いたら止める
        self.assertEqual([self._bins_frame(orch, 0.9, 0.7) for _ in range(3)], [False, True, True])

    def test_user_p_bins_does_not_stop_for_a_short_backchannel(self) -> None:
        orch = self._orch("user_p_bins")
        # 「うん」のようにすぐ話し終える声は、この先の確率が低い
        self.assertEqual([self._bins_frame(orch, 0.9, v) for v in (0.2, 0.6, 0.3, 0.6, 0.2)], [False] * 5)
        # 声が無ければ（VAD が低い）確率が高くても止めない
        self.assertEqual([self._bins_frame(orch, 0.1, 0.9) for _ in range(3)], [False] * 3)

    def test_user_p_bins_falls_back_to_p_now_without_bins(self) -> None:
        orch = self._orch("user_p_bins")
        self.assertTrue(self._frame(orch, 0.9, 0.2, 0.8))
        self.assertFalse(self._frame(orch, 0.9, 0.7, 0.3))


if __name__ == "__main__":
    unittest.main()
