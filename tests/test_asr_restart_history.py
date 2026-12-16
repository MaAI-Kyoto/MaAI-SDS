"""対話中に ASR を入れ直しても、新しい発話が履歴の古い行を上書きしないこと。

入れ直すと ASR の発話番号（utterance_index）が 0 に戻る。番号だけで行を探すと最初の発話の行が書き換わり、
履歴がシステムの返事で終わるので、LLM が空の応答を返し続けた（2026-12-17 の対話）。
"""

from __future__ import annotations

import queue
import unittest
from types import SimpleNamespace

from maai_sds.dialog.orchestrator import DialogOrchestrator
from maai_sds.dialog.runtime import VoiceDialogRuntime


def _asr(text: str, index: int, *, final: bool = True) -> dict:
    return {"text": text, "utterance_index": index, "is_final": final, "is_streaming": True}


class AsrRestartHistoryTest(unittest.TestCase):
    def _orch(self) -> DialogOrchestrator:
        orch = DialogOrchestrator()
        orch.start({"maai_turn_threshold": 0.5})
        orch.state.opening_tts_pending = False
        for index, (user, system) in enumerate([("こんにちは", "こんにちは。"), ("趣味はラーメン巡りです", "素敵ですね！")]):
            orch.on_asr_result(_asr(user, index))
            orch.state.messages.append({"role": "assistant", "content": system})
        return orch

    @staticmethod
    def _contents(orch: DialogOrchestrator) -> list[str]:
        return [str(m["content"]) for m in orch.state.messages[1:]]

    def test_new_utterance_is_appended_after_a_restart(self) -> None:
        orch = self._orch()
        before = self._contents(orch)
        orch.on_asr_worker_started()
        orch.on_asr_result(_asr("なんか最近", 0, final=False))
        orch.on_asr_result(_asr("最近食べた豚骨ラーメンが美味しかった", 0))
        self.assertEqual(self._contents(orch), before + ["最近食べた豚骨ラーメンが美味しかった"])
        self.assertEqual(orch.state.messages[-1]["role"], "user")

    def test_without_a_restart_the_same_utterance_is_updated(self) -> None:
        orch = self._orch()
        orch.on_asr_result(_asr("最近食べた", 2, final=False))
        orch.on_asr_result(_asr("最近食べたラーメン", 2))
        self.assertEqual(self._contents(orch)[-1], "最近食べたラーメン")
        self.assertEqual(len(self._contents(orch)), 5)

    def test_worker_ready_is_queued_before_its_results(self) -> None:
        # 結果と同じキューに入れるので、新しいワーカーの最初の結果より必ず先に処理される
        ready: list[str] = []
        runtime = SimpleNamespace(
            _event_queue=queue.Queue(),
            _supervisor=SimpleNamespace(
                mark_asr_ready=lambda: ready.append("asr"), mark_asr_compare_ready=lambda: ready.append("compare"),
            ),
        )
        forward = VoiceDialogRuntime.forward_asr_ingress_event
        forward(runtime, {"type": "ready"}, mark_ready=False, mark_compare_ready=True)
        self.assertTrue(runtime._event_queue.empty())
        forward(runtime, {"type": "ready"}, mark_ready=True)
        self.assertEqual(runtime._event_queue.get_nowait(), {"type": "asr_worker_started"})
        self.assertEqual(ready, ["compare", "asr"])


if __name__ == "__main__":
    unittest.main()
