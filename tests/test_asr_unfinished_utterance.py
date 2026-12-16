"""途中結果だけで確定の出なかった発話の番号を、次の発話が使い回さないこと。

使い回すと、対話側が次の発話で前の行を上書きする。間に返事が入っていると履歴がシステムの返事で終わり、
LLM が何も返さない（音声入力を話の途中で取り直したときなど。2026-12-17）。
"""

from __future__ import annotations

import queue
import threading
import unittest

from maai_sds.asr.service import ASRService
from maai_sds.dialog.orchestrator import DialogOrchestrator


class UnfinishedUtteranceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.results: list = []
        service = object.__new__(ASRService)
        service._utterance_index_counter = 0
        service._active_utterance_index = None
        service._active_segment_serial = None
        service._last_partial_for_flush = None
        service._end_to_end_latency_sec = lambda _ts: 0.0
        service.transcript_queue = queue.Queue(maxsize=100)
        service.on_result = self.results.append
        service.on_force_finalize_outcome = None
        service.on_inference_state = None
        service.verbose = False
        service.sample_rate = 16000
        service.min_segment_sec = 0.4
        service.nonstream_pseudo_enabled = True
        service.nonstream_pseudo_chunk_sec = 0.2
        service._inference_busy = False
        service._inference_state_lock = threading.Lock()
        service._resolve_segment_bounds = lambda start, end, _n: (start or 0.0, end or 0.0)
        service.inference_queue = queue.Queue()
        service._stop_event = threading.Event()
        service.asr_engine = "test"
        self.service = service

    def _run(self, items: list[tuple[int, str, str]]) -> None:
        """(区間, partial/final, 認識結果) を推論ループに流す。"""
        texts = [text for _serial, _mode, text in items]

        def decode(_audio, _start, end, *, is_final, is_streaming) -> bool:
            text = texts.pop(0)
            if text:
                self.service._publish_result(
                    text=text, end_ts=end, engine="test", is_final=is_final, is_streaming=is_streaming)
            if not texts:
                self.service._stop_event.set()
            return bool(text)

        self.service._decode_segment = decode
        for serial, mode, _text in items:
            self.service.inference_queue.put({"audio": [0.0] * 16000, "result_mode": mode, "segment_serial": serial})
        thread = threading.Thread(target=self.service._asr_loop, daemon=True)
        thread.start()
        thread.join(timeout=5.0)
        self.assertFalse(thread.is_alive())

    def test_numbers_are_shared_only_within_an_utterance(self) -> None:
        self._run([(1, "partial", "そん"), (1, "final", "そんな感じです"), (2, "partial", "料理"), (2, "final", "料理が")])
        self.assertEqual([r.utterance_index for r in self.results], [0, 0, 1, 1])

    def test_an_utterance_without_a_final_keeps_its_own_number(self) -> None:
        # 1 は final が空（途中結果だけ）、2 は final が来ないまま捨てられた
        self._run([(1, "partial", "そん"), (1, "final", ""), (2, "partial", "おと"), (3, "partial", "料理"), (3, "final", "料理が")])
        self.assertEqual([r.utterance_index for r in self.results], [0, 1, 2, 2])

    def test_the_history_ends_with_the_new_utterance(self) -> None:
        self._run([(1, "partial", "そんな感じ"), (1, "final", ""), (2, "final", "料理がお上手なんですね")])
        orch = DialogOrchestrator()
        orch.start({})
        orch.state.opening_tts_pending = False
        for i, result in enumerate(self.results):
            orch.on_asr_result({"text": result.text, "utterance_index": result.utterance_index,
                                "is_final": result.is_final, "is_streaming": True})
            if i == 0:
                orch.state.messages.append({"role": "assistant", "content": "なるほど。"})
        self.assertEqual([m["content"] for m in orch.state.messages[1:]],
                         ["そんな感じ", "なるほど。", "料理がお上手なんですね"])


if __name__ == "__main__":
    unittest.main()
