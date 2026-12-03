"""メイン画面の会話の欄（gui/chat_view.py）。"""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtWidgets import QApplication
except ImportError:  # pragma: no cover
    QApplication = None


@unittest.skipIf(QApplication is None, "PySide6 is not installed")
class ChatViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_updates_only_changed_bubbles(self) -> None:
        from maai_sds.gui.chat_view import ChatView

        view = ChatView()
        view.resize(600, 400)
        view.set_items([("assistant", "こんにちは"), ("user_partial", "今日は")])
        first = [row.widget for row in view._rows]
        # 認識の途中結果が伸びるだけなら、吹き出しは作り直さない。
        view.set_items([("assistant", "こんにちは"), ("user_partial", "今日は疲れた")])
        self.assertEqual([row.widget for row in view._rows], first)
        self.assertEqual(view.items()[-1], ("user_partial", "今日は疲れた"))
        # 途中結果が確定して役割が変わったら、その吹き出しから作り直す。
        view.set_items([("assistant", "こんにちは"), ("user", "今日は疲れた"), ("assistant_streaming", "それは")])
        self.assertIs(view._rows[0].widget, first[0])
        self.assertEqual([r for r, _t in view.items()], ["assistant", "user", "assistant_streaming"])
        view.set_items([])
        self.assertEqual(view.items(), [])
        self.assertFalse(view._placeholder.isHidden())

    def test_chat_shows_confirmed_only_and_live_box_shows_progress(self) -> None:
        from types import SimpleNamespace

        from maai_sds.gui.controller import MMDAgentController

        fake = SimpleNamespace(
            _voice_dialog_messages=[
                {"role": "system", "content": "あなたは…（プロンプト）"},
                {"role": "user", "content": "やあ"},
                {"role": "assistant", "content": "こんにちは"},
            ],
            _voice_dialog_pending_texts=["確定済みの発話"],
            _voice_dialog_current_partial="認識中の",
            _voice_dialog_streaming_assistant_full="こんにちは",
            _voice_dialog_tts_confirmed_segments=[],
        )
        fake._voice_dialog_streaming_text = lambda: MMDAgentController._voice_dialog_streaming_text(fake)
        # 会話の欄: プロンプト・認識中・生成中は出さない。確定した発話と応答だけ。
        items = MMDAgentController._voice_dialog_chat_items(fake)
        self.assertEqual(items, [("user", "やあ"), ("assistant", "こんにちは"), ("user", "確定済みの発話")])
        # 進行中の欄: 応答が履歴に入ったら生成中は空。
        self.assertEqual(MMDAgentController._voice_dialog_live_texts(fake), ("認識中の", ""))
        fake._voice_dialog_streaming_assistant_full = "次の応答"
        self.assertEqual(MMDAgentController._voice_dialog_live_texts(fake), ("認識中の", "次の応答"))

    def test_live_box_clears_when_reply_is_cut_or_dropped(self) -> None:
        """途中で止めた返事・鳴らさずに捨てた先読みが「生成中」の欄に残らない。"""
        from maai_sds.gui.orchestrator_events import OrchestratorEventMixin

        emitted: list[dict] = []

        class Fake(OrchestratorEventMixin):
            _voice_dialog_active = True
            _voice_dialog_starting = False
            _voice_dialog_messages: list = []
            _voice_dialog_pending_texts: list = []
            _voice_dialog_current_partial = ""
            voice_dialog_llm_chunk_signal = type("S", (), {"emit": staticmethod(emitted.append)})()
            process_output_signal = type("S", (), {"emit": staticmethod(lambda *_a: None)})()
            maai_plot_window = None

            def _request_voice_dialog_history_refresh(self) -> None:
                pass

        def snap(fake: Fake, *, in_progress: bool, pending: str, said: str = "") -> None:
            msgs = [{"role": "user", "content": "やあ"}] + ([{"role": "assistant", "content": said}] if said else [])
            fake._orch_ev_history_snapshot(
                {"history": {"messages": msgs, "llm_in_progress": in_progress, "pending_assistant_text": pending}},
                "history_snapshot")

        fake = Fake()
        # 返事を書いている途中・作り終えて読み上げている間は消さない
        snap(fake, in_progress=True, pending="")
        fake._orch_ev_llm_chunk({"assistant_text": "東京の味噌ラーメン、"}, "llm_chunk")
        snap(fake, in_progress=False, pending="")  # 先読みは llm_in_progress が立たない
        fake._orch_ev_llm_done({"ok": True, "assistant_text": "東京の味噌ラーメン、いいですね。お店は？"}, "llm_done")
        snap(fake, in_progress=False, pending="東京の味噌ラーメン、いいですね。お店は？", said="東京の味噌ラーメン、いいですね。")
        self.assertEqual(emitted, [{"assistant_text": "東京の味噌ラーメン、"}])
        # 途中で止めた（鳴らした分だけ履歴に入り、返事は終わった）ら空にする。1 回だけ送る
        snap(fake, in_progress=False, pending="", said="東京の味噌ラーメン、いいですね。")
        snap(fake, in_progress=False, pending="", said="東京の味噌ラーメン、いいですね。")
        self.assertEqual(emitted[-1], {"assistant_text": ""})
        self.assertEqual(len(emitted), 2)
        # 先読みを鳴らさずに捨てた（LLM の取り消し）ときも空にする
        fake._orch_ev_llm_chunk({"assistant_text": "濃厚なスープ"}, "llm_chunk")
        fake._orch_ev_llm_done({"ok": False, "assistant_text": ""}, "llm_done")
        snap(fake, in_progress=False, pending="")
        self.assertEqual(emitted[-1], {"assistant_text": ""})


if __name__ == "__main__":
    unittest.main()
