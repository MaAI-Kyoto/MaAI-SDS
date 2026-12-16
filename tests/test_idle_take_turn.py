"""沈黙でターンを取る設定（voice_dialog_idle_take_turn_sec）が、システムの返事の途中で働かないこと。"""

from __future__ import annotations

import time
import unittest

from maai_sds.dialog.orchestrator import DialogOrchestrator


class IdleTakeTurnTest(unittest.TestCase):
    def _orch(self, *, pseudo: bool = True) -> DialogOrchestrator:
        orch = DialogOrchestrator()
        orch.start({
            "maai_turn_threshold": 0.5,
            "voice_dialog_idle_take_turn_sec": 2.5,
            "asr_nonstream_pseudo_enabled": pseudo,
        })
        st = orch.state
        st.opening_tts_pending = False
        st.turn_blocked_until_user_speech = False  # ユーザーの声でロックが外れた
        st.last_user_speech_detect_wall_ts = time.time() - 3.0
        orch.state.messages.append({"role": "user", "content": "あんまりないですかね"})
        return orch

    @staticmethod
    def _took_turn(orch: DialogOrchestrator) -> bool:
        return any(ev.get("type") == "turn" for ev in orch.on_tick())

    def _reply(self, orch: DialogOrchestrator) -> None:
        orch.on_tts_audible()
        orch.on_llm_finished(ok=True, assistant_text="そうなんですね。それなら、何に挑戦してみたいですか？")

    def test_silence_after_the_user_takes_the_turn(self) -> None:
        self.assertTrue(self._took_turn(self._orch()))

    def test_not_while_the_reply_is_playing(self) -> None:
        orch = self._orch()
        self._reply(orch)
        orch.on_assistant_segment_played("そうなんですね。")
        self.assertFalse(self._took_turn(orch))

    def test_not_after_the_reply_while_the_user_is_thinking(self) -> None:
        orch = self._orch()
        self._reply(orch)
        orch.on_tts_done()
        orch.state.last_tts_done_wall_ts = time.time() - 10.0
        self.assertFalse(self._took_turn(orch))

    def test_a_new_utterance_is_counted_from_the_end_of_the_reply(self) -> None:
        orch = self._orch()
        self._reply(orch)
        orch.on_tts_done()
        orch.state.messages.append({"role": "user", "content": "えっと、旅行かな"})
        self.assertFalse(self._took_turn(orch))  # 話し終えたばかり
        orch.state.last_tts_done_wall_ts = time.time() - 3.0
        self.assertTrue(self._took_turn(orch))

    def test_text_waiting_outside_the_history_counts(self) -> None:
        # 疑似ストリーミングでない ASR では、ターンを取るまで発話が履歴に入らない
        orch = self._orch(pseudo=False)
        orch.state.messages.pop()
        self.assertFalse(self._took_turn(orch))
        orch.state.pending_texts.append("旅行かな")
        self.assertTrue(self._took_turn(orch))


if __name__ == "__main__":
    unittest.main()
